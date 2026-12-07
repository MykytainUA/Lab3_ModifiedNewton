using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Lab3_ModifiedNewton;

public readonly record struct NewtonSolveResult(
    int OuterIterations,
    int TotalInnerIterations,
    bool Converged,
    double FinalStepNorm);

[StructLayout(LayoutKind.Explicit, Size = 64)]
internal struct PaddedDouble
{
    [FieldOffset(0)]
    public double Value;
}

/// <summary>
/// Sequential and Parallel Modified Newton solvers for SNAE:
///   F(X) = A*X + gamma*(sin(X) + 0.25*X^3) - B = 0
///   X^{(m+1)} = X^{(m)} - W^{-1}[X^{(0)}] * F[X^{(m)}]
///
/// Implements:
/// 1) Direct Modified Newton via one-time Gauss-Jordan inversion of W(X^(0)) on dense matrices.
/// 2) Combined Modified Newton + Jacobi (2b + 1a) on both dense and sparse CSR matrices.
/// </summary>
public static unsafe class ModifiedNewtonSolvers
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotProduct(double* a, double* b, int n)
    {
        double sum = 0.0;
        int j = 0;
        int vecSize = Vector<double>.Count;

        if (Vector.IsHardwareAccelerated && n >= vecSize)
        {
            var acc = Vector<double>.Zero;
            int limit = n - vecSize;
            for (; j <= limit; j += vecSize)
            {
                acc += Unsafe.ReadUnaligned<Vector<double>>(a + j)
                     * Unsafe.ReadUnaligned<Vector<double>>(b + j);
            }
            sum = Vector.Sum(acc);
        }

        for (; j < n; j++)
            sum += a[j] * b[j];

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotProductRange(double* rowPtr, double* xPtr, int start, int end)
    {
        double sum = 0.0;
        int j = start;
        int vecSize = Vector<double>.Count;

        if (Vector.IsHardwareAccelerated && end - start >= vecSize)
        {
            var acc = Vector<double>.Zero;
            int limit = end - vecSize;
            for (; j <= limit; j += vecSize)
            {
                acc += Unsafe.ReadUnaligned<Vector<double>>(rowPtr + j)
                     * Unsafe.ReadUnaligned<Vector<double>>(xPtr + j);
            }
            sum = Vector.Sum(acc);
        }

        for (; j < end; j++)
            sum += rowPtr[j] * xPtr[j];

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleRowSimd(double* row, double factor, int start, int n)
    {
        int j = start;
        int vecSize = Vector<double>.Count;
        if (Vector.IsHardwareAccelerated && n - start >= vecSize)
        {
            var vf = new Vector<double>(factor);
            int limit = n - vecSize;
            for (; j <= limit; j += vecSize)
            {
                var v = Unsafe.ReadUnaligned<Vector<double>>(row + j) * vf;
                Unsafe.WriteUnaligned(row + j, v);
            }
        }
        for (; j < n; j++)
            row[j] *= factor;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EliminateRowSimd(double* targetRow, double* pivotRow, double factor, int start, int n)
    {
        int j = start;
        int vecSize = Vector<double>.Count;
        if (Vector.IsHardwareAccelerated && n - start >= vecSize)
        {
            var vf = new Vector<double>(factor);
            int limit = n - vecSize;
            for (; j <= limit; j += vecSize)
            {
                var vt = Unsafe.ReadUnaligned<Vector<double>>(targetRow + j);
                var vp = Unsafe.ReadUnaligned<Vector<double>>(pivotRow + j);
                Unsafe.WriteUnaligned(targetRow + j, vt - vf * vp);
            }
        }
        for (; j < n; j++)
            targetRow[j] -= factor * pivotRow[j];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SwapRows(double* m, int rowA, int rowB, int n)
    {
        double* pA = m + (long)rowA * n;
        double* pB = m + (long)rowB * n;
        for (int j = 0; j < n; j++)
        {
            double tmp = pA[j];
            pA[j] = pB[j];
            pB[j] = tmp;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double NonlinearTerm(double xi, double gamma)
        => gamma * (Math.Sin(xi) + 0.25 * xi * xi * xi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double NonlinearDerivative(double xi, double gamma)
        => gamma * (Math.Cos(xi) + 0.75 * xi * xi);

    /// <summary>
    /// 1) Sequential Direct Modified Newton for Dense SNAE:
    ///    One-time Gauss-Jordan inversion of W(X^(0)), then X^(m+1) = X^(m) - W0^{-1} * F(X^(m)).
    /// </summary>
    public static NewtonSolveResult SolveDenseDirectSequential(
        NativeArray<double> matrixA,
        NativeArray<double> vectorB,
        NativeArray<double> solutionX,
        int n,
        double gamma = 0.5,
        double epsilon = 1e-10,
        int maxIterations = 500)
    {
        using var w0 = new NativeArray<double>(n * n);
        using var w0Inv = new NativeArray<double>(n * n, zeroInit: true);
        using var fVec = new NativeArray<double>(n);

        double* aPtr = matrixA.Pointer;
        double* bPtr = vectorB.Pointer;
        double* xPtr = solutionX.Pointer;
        double* wPtr = w0.Pointer;
        double* invPtr = w0Inv.Pointer;
        double* fPtr = fVec.Pointer;

        // Initial approximation X^(0) = 0
        solutionX.Clear();

        // Stage 1: Build W0 = W(X^(0)) and Identity matrix I
        for (int i = 0; i < n; i++)
        {
            long rowOff = (long)i * n;
            Buffer.MemoryCopy(aPtr + rowOff, wPtr + rowOff, (long)n * sizeof(double), (long)n * sizeof(double));
            wPtr[rowOff + i] += NonlinearDerivative(xPtr[i], gamma);
            invPtr[rowOff + i] = 1.0;
        }

        // Stage 2: One-time Gauss-Jordan inversion with partial pivoting
        for (int k = 0; k < n; k++)
        {
            int pivotRow = k;
            double maxAbs = Math.Abs(wPtr[(long)k * n + k]);
            for (int r = k + 1; r < n; r++)
            {
                double val = Math.Abs(wPtr[(long)r * n + k]);
                if (val > maxAbs)
                {
                    maxAbs = val;
                    pivotRow = r;
                }
            }
            if (maxAbs < 1e-15)
                throw new InvalidOperationException($"Singular Jacobian matrix at column {k}.");

            if (pivotRow != k)
            {
                SwapRows(wPtr, k, pivotRow, n);
                SwapRows(invPtr, k, pivotRow, n);
            }

            double* wPivot = wPtr + (long)k * n;
            double* invPivot = invPtr + (long)k * n;
            double invDiag = 1.0 / wPivot[k];
            wPivot[k] = 1.0;
            ScaleRowSimd(wPivot, invDiag, k + 1, n);
            ScaleRowSimd(invPivot, invDiag, 0, n);

            for (int i = 0; i < n; i++)
            {
                if (i == k) continue;
                double* wRow = wPtr + (long)i * n;
                double factor = wRow[k];
                if (factor == 0.0) continue;
                wRow[k] = 0.0;
                EliminateRowSimd(wRow, wPivot, factor, k + 1, n);
                EliminateRowSimd(invPtr + (long)i * n, invPivot, factor, 0, n);
            }
        }

        // Stage 3: Modified Newton iterations using fixed W0^{-1}
        int iter = 0;
        double maxStep = double.MaxValue;
        bool converged = false;

        for (iter = 1; iter <= maxIterations; iter++)
        {
            for (int i = 0; i < n; i++)
            {
                double xi = xPtr[i];
                fPtr[i] = DotProduct(aPtr + (long)i * n, xPtr, n) + NonlinearTerm(xi, gamma) - bPtr[i];
            }

            maxStep = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dx = -DotProduct(invPtr + (long)i * n, fPtr, n);
                xPtr[i] += dx;
                double adx = Math.Abs(dx);
                if (adx > maxStep) maxStep = adx;
            }

            if (maxStep < epsilon)
            {
                converged = true;
                break;
            }
        }

        return new NewtonSolveResult(converged ? iter : maxIterations, 0, converged, maxStep);
    }

    /// <summary>
    /// 2) Sequential Combined Modified Newton + Jacobi for Dense SNAE (2b + 1a).
    ///    Solves W(X^(0)) * dX = -F(X^(m)) via Jacobi without O(N^3) matrix inversion.
    /// </summary>
    public static NewtonSolveResult SolveDenseCombinedSequential(
        NativeArray<double> matrixA,
        NativeArray<double> vectorB,
        NativeArray<double> solutionX,
        int n,
        double gamma = 0.5,
        double epsilon = 1e-10,
        double innerEpsilon = 1e-12,
        int maxOuter = 500,
        int maxInner = 2000)
    {
        using var w0 = new NativeArray<double>(n * n);
        using var invDiagW0 = new NativeArray<double>(n);
        using var rhsVec = new NativeArray<double>(n);
        using var dxBufA = new NativeArray<double>(n);
        using var dxBufB = new NativeArray<double>(n);

        double* aPtr = matrixA.Pointer;
        double* bPtr = vectorB.Pointer;
        double* xPtr = solutionX.Pointer;
        double* wPtr = w0.Pointer;
        double* invDiag = invDiagW0.Pointer;
        double* rhsPtr = rhsVec.Pointer;

        solutionX.Clear();

        // Build W0 = W(X^(0)) once
        for (int i = 0; i < n; i++)
        {
            long rowOff = (long)i * n;
            Buffer.MemoryCopy(aPtr + rowOff, wPtr + rowOff, (long)n * sizeof(double), (long)n * sizeof(double));
            double diag = wPtr[rowOff + i] + NonlinearDerivative(xPtr[i], gamma);
            wPtr[rowOff + i] = diag;
            invDiag[i] = 1.0 / diag;
        }

        int totalInner = 0;
        int outer = 0;
        double maxStep = double.MaxValue;
        bool converged = false;

        for (outer = 1; outer <= maxOuter; outer++)
        {
            for (int i = 0; i < n; i++)
            {
                double xi = xPtr[i];
                rhsPtr[i] = -(DotProduct(aPtr + (long)i * n, xPtr, n) + NonlinearTerm(xi, gamma) - bPtr[i]);
            }

            dxBufA.Clear();
            double* dxOld = dxBufA.Pointer;
            double* dxNew = dxBufB.Pointer;

            for (int k = 1; k <= maxInner; k++)
            {
                totalInner++;
                double innerDiff = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double* wRow = wPtr + (long)i * n;
                    double sum = DotProductRange(wRow, dxOld, 0, i)
                               + DotProductRange(wRow, dxOld, i + 1, n);
                    double val = (rhsPtr[i] - sum) * invDiag[i];
                    dxNew[i] = val;
                    double diff = Math.Abs(val - dxOld[i]);
                    if (diff > innerDiff) innerDiff = diff;
                }

                double* tmp = dxOld;
                dxOld = dxNew;
                dxNew = tmp;

                if (innerDiff < innerEpsilon)
                    break;
            }

            maxStep = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dx = dxOld[i];
                xPtr[i] += dx;
                double adx = Math.Abs(dx);
                if (adx > maxStep) maxStep = adx;
            }

            if (maxStep < epsilon)
            {
                converged = true;
                break;
            }
        }

        return new NewtonSolveResult(converged ? outer : maxOuter, totalInner, converged, maxStep);
    }

    /// <summary>
    /// 3) Sequential Combined Modified Newton + Jacobi for Sparse CSR SNAE (2b + 1a).
    ///    Preserves O(nnz) sparse storage without dense fill-in.
    /// </summary>
    public static NewtonSolveResult SolveSparseCombinedSequential(
        SparseCsrMatrix matrixA,
        NativeArray<double> vectorB,
        NativeArray<double> solutionX,
        double gamma = 0.5,
        double epsilon = 1e-10,
        double innerEpsilon = 1e-12,
        int maxOuter = 500,
        int maxInner = 2000)
    {
        int n = matrixA.N;
        using var invDiagW0 = new NativeArray<double>(n);
        using var rhsVec = new NativeArray<double>(n);
        using var dxBufA = new NativeArray<double>(n);
        using var dxBufB = new NativeArray<double>(n);

        int* rowPtr = matrixA.RowPtr.Pointer;
        int* colIdx = matrixA.ColIndices.Pointer;
        double* values = matrixA.Values.Pointer;
        double* aDiag = matrixA.Diagonal.Pointer;
        double* bPtr = vectorB.Pointer;
        double* xPtr = solutionX.Pointer;
        double* invDiag = invDiagW0.Pointer;
        double* rhsPtr = rhsVec.Pointer;

        solutionX.Clear();

        // Off-diagonal entries of W(X^(0)) coincide with A; only diagonal gets +NonlinearDerivative(X^(0))
        for (int i = 0; i < n; i++)
        {
            double diag = aDiag[i] + NonlinearDerivative(xPtr[i], gamma);
            invDiag[i] = 1.0 / diag;
        }

        int totalInner = 0;
        int outer = 0;
        double maxStep = double.MaxValue;
        bool converged = false;

        for (outer = 1; outer <= maxOuter; outer++)
        {
            for (int i = 0; i < n; i++)
            {
                double ax = 0.0;
                int s = rowPtr[i];
                int e = rowPtr[i + 1];
                for (int idx = s; idx < e; idx++)
                    ax += values[idx] * xPtr[colIdx[idx]];

                rhsPtr[i] = -(ax + NonlinearTerm(xPtr[i], gamma) - bPtr[i]);
            }

            dxBufA.Clear();
            double* dxOld = dxBufA.Pointer;
            double* dxNew = dxBufB.Pointer;

            for (int k = 1; k <= maxInner; k++)
            {
                totalInner++;
                double innerDiff = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double sum = 0.0;
                    int s = rowPtr[i];
                    int e = rowPtr[i + 1];
                    for (int idx = s; idx < e; idx++)
                    {
                        int col = colIdx[idx];
                        if (col != i)
                            sum += values[idx] * dxOld[col];
                    }

                    double val = (rhsPtr[i] - sum) * invDiag[i];
                    dxNew[i] = val;
                    double diff = Math.Abs(val - dxOld[i]);
                    if (diff > innerDiff) innerDiff = diff;
                }

                double* tmp = dxOld;
                dxOld = dxNew;
                dxNew = tmp;

                if (innerDiff < innerEpsilon)
                    break;
            }

            maxStep = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dx = dxOld[i];
                xPtr[i] += dx;
                double adx = Math.Abs(dx);
                if (adx > maxStep) maxStep = adx;
            }

            if (maxStep < epsilon)
            {
                converged = true;
                break;
            }
        }

        return new NewtonSolveResult(converged ? outer : maxOuter, totalInner, converged, maxStep);
    }

    public static double ComputeDenseResidual(NativeArray<double> a, NativeArray<double> b, NativeArray<double> x, int n, double gamma)
    {
        double* aPtr = a.Pointer;
        double* bPtr = b.Pointer;
        double* xPtr = x.Pointer;
        double maxRes = 0.0;
        for (int i = 0; i < n; i++)
        {
            double val = Math.Abs(DotProduct(aPtr + (long)i * n, xPtr, n) + NonlinearTerm(xPtr[i], gamma) - bPtr[i]);
            if (val > maxRes) maxRes = val;
        }
        return maxRes;
    }

    public static double ComputeSparseResidual(SparseCsrMatrix a, NativeArray<double> b, NativeArray<double> x, double gamma)
    {
        int n = a.N;
        int* rowPtr = a.RowPtr.Pointer;
        int* colIdx = a.ColIndices.Pointer;
        double* values = a.Values.Pointer;
        double* bPtr = b.Pointer;
        double* xPtr = x.Pointer;
        double maxRes = 0.0;

        for (int i = 0; i < n; i++)
        {
            double ax = 0.0;
            for (int idx = rowPtr[i]; idx < rowPtr[i + 1]; idx++)
                ax += values[idx] * xPtr[colIdx[idx]];
            double val = Math.Abs(ax + NonlinearTerm(xPtr[i], gamma) - bPtr[i]);
            if (val > maxRes) maxRes = val;
        }
        return maxRes;
    }

    public static double ComputeMaxAbsoluteError(NativeArray<double> xSeq, NativeArray<double> xPar, int n)
    {
        double* p1 = xSeq.Pointer;
        double* p2 = xPar.Pointer;
        double maxErr = 0.0;
        for (int i = 0; i < n; i++)
        {
            double e = Math.Abs(p1[i] - p2[i]);
            if (e > maxErr) maxErr = e;
        }
        return maxErr;
    }

    /// <summary>
    /// Persistent multi-threaded Modified Newton engine (p = 16 logical threads)
    /// using coarse-grained block decomposition and monotonic spin-barriers.
    /// </summary>
    public sealed class ParallelModifiedNewtonEngine : IDisposable
    {
        private enum JobMode { None, DenseDirect, DenseCombined, SparseCombined, Shutdown }

        private readonly int _threadCount;
        private readonly Thread[] _workers;
        private readonly PaddedDouble[] _localMax;
        private readonly int[] _rowStarts;
        private readonly int[] _rowEnds;

        private int _dispatchGen;
        private JobMode _mode;
        private volatile bool _disposed;

        // Monotonic barrier synchronization
        private int _barrierRemaining;
        private int _barrierEpoch;
        private int _workersActive;

        // Shared problem parameters
        private int _n;
        private double _gamma;
        private double _epsilon;
        private double _innerEpsilon;
        private int _maxOuter;
        private int _maxInner;

        private double* _aPtr;
        private int* _csrRowPtr;
        private int* _csrColIdx;
        private double* _csrValues;
        private double* _aDiagPtr;
        private double* _bPtr;
        private double* _xPtr;
        private double* _wPtr;
        private double* _invPtr;
        private double* _invDiagPtr;
        private double* _fOrRhsPtr;
        private double* _dxOld;
        private double* _dxNew;

        // Loop coordination state
        private int _outerIter;
        private int _totalInner;
        private volatile bool _outerDone;
        private volatile bool _innerDone;
        private volatile bool _converged;
        private double _finalMaxStep;

        public int ThreadCount => _threadCount;

        public ParallelModifiedNewtonEngine(int threadCount)
        {
            _threadCount = threadCount;
            _localMax = new PaddedDouble[threadCount];
            _rowStarts = new int[threadCount];
            _rowEnds = new int[threadCount];

            _workers = new Thread[threadCount - 1];
            for (int r = 1; r < threadCount; r++)
            {
                int id = r;
                var t = new Thread(() => WorkerLoop(id))
                {
                    IsBackground = true,
                    Priority = ThreadPriority.Normal,
                    Name = $"NewtonWorker_{id}"
                };
                _workers[r - 1] = t;
                t.Start();
            }
        }

        private void ComputeBlockRanges(int n)
        {
            int baseCount = n / _threadCount;
            int rem = n % _threadCount;
            int offset = 0;
            for (int r = 0; r < _threadCount; r++)
            {
                int count = baseCount + (r < rem ? 1 : 0);
                _rowStarts[r] = offset;
                offset += count;
                _rowEnds[r] = offset;
            }
        }

        public NewtonSolveResult SolveDenseDirect(
            NativeArray<double> matrixA,
            NativeArray<double> vectorB,
            NativeArray<double> solutionX,
            int n,
            double gamma = 0.5,
            double epsilon = 1e-10,
            int maxIterations = 500)
        {
            using var w0 = new NativeArray<double>(n * n);
            using var w0Inv = new NativeArray<double>(n * n, zeroInit: true);
            using var fVec = new NativeArray<double>(n);

            solutionX.Clear();

            _n = n;
            _gamma = gamma;
            _epsilon = epsilon;
            _maxOuter = maxIterations;
            _aPtr = matrixA.Pointer;
            _bPtr = vectorB.Pointer;
            _xPtr = solutionX.Pointer;
            _wPtr = w0.Pointer;
            _invPtr = w0Inv.Pointer;
            _fOrRhsPtr = fVec.Pointer;

            ComputeBlockRanges(n);
            RunJob(JobMode.DenseDirect);

            return new NewtonSolveResult(_outerIter, 0, _converged, _finalMaxStep);
        }

        public NewtonSolveResult SolveDenseCombined(
            NativeArray<double> matrixA,
            NativeArray<double> vectorB,
            NativeArray<double> solutionX,
            int n,
            double gamma = 0.5,
            double epsilon = 1e-10,
            double innerEpsilon = 1e-12,
            int maxOuter = 500,
            int maxInner = 2000)
        {
            using var w0 = new NativeArray<double>(n * n);
            using var invDiag = new NativeArray<double>(n);
            using var rhsVec = new NativeArray<double>(n);
            using var dxBufA = new NativeArray<double>(n);
            using var dxBufB = new NativeArray<double>(n);

            solutionX.Clear();

            _n = n;
            _gamma = gamma;
            _epsilon = epsilon;
            _innerEpsilon = innerEpsilon;
            _maxOuter = maxOuter;
            _maxInner = maxInner;
            _aPtr = matrixA.Pointer;
            _bPtr = vectorB.Pointer;
            _xPtr = solutionX.Pointer;
            _wPtr = w0.Pointer;
            _invDiagPtr = invDiag.Pointer;
            _fOrRhsPtr = rhsVec.Pointer;
            _dxOld = dxBufA.Pointer;
            _dxNew = dxBufB.Pointer;

            ComputeBlockRanges(n);
            RunJob(JobMode.DenseCombined);

            return new NewtonSolveResult(_outerIter, _totalInner, _converged, _finalMaxStep);
        }

        public NewtonSolveResult SolveSparseCombined(
            SparseCsrMatrix matrixA,
            NativeArray<double> vectorB,
            NativeArray<double> solutionX,
            double gamma = 0.5,
            double epsilon = 1e-10,
            double innerEpsilon = 1e-12,
            int maxOuter = 500,
            int maxInner = 2000)
        {
            int n = matrixA.N;
            using var invDiag = new NativeArray<double>(n);
            using var rhsVec = new NativeArray<double>(n);
            using var dxBufA = new NativeArray<double>(n);
            using var dxBufB = new NativeArray<double>(n);

            solutionX.Clear();

            _n = n;
            _gamma = gamma;
            _epsilon = epsilon;
            _innerEpsilon = innerEpsilon;
            _maxOuter = maxOuter;
            _maxInner = maxInner;
            _csrRowPtr = matrixA.RowPtr.Pointer;
            _csrColIdx = matrixA.ColIndices.Pointer;
            _csrValues = matrixA.Values.Pointer;
            _aDiagPtr = matrixA.Diagonal.Pointer;
            _bPtr = vectorB.Pointer;
            _xPtr = solutionX.Pointer;
            _invDiagPtr = invDiag.Pointer;
            _fOrRhsPtr = rhsVec.Pointer;
            _dxOld = dxBufA.Pointer;
            _dxNew = dxBufB.Pointer;

            ComputeBlockRanges(n);
            RunJob(JobMode.SparseCombined);

            return new NewtonSolveResult(_outerIter, _totalInner, _converged, _finalMaxStep);
        }

        private void RunJob(JobMode mode)
        {
            _barrierRemaining = _threadCount;
            _workersActive = _threadCount - 1;
            _outerIter = 0;
            _totalInner = 0;
            _outerDone = false;
            _innerDone = false;
            _converged = false;
            _finalMaxStep = double.MaxValue;
            _mode = mode;

            int startEpoch = Volatile.Read(ref _barrierEpoch);
            Interlocked.Increment(ref _dispatchGen);

            ExecuteJob(0, mode, startEpoch);

            var spinner = new SpinWait();
            while (Volatile.Read(ref _workersActive) != 0)
                spinner.SpinOnce(-1);
        }

        private void WorkerLoop(int workerId)
        {
            int lastGen = 0;
            var spinner = new SpinWait();

            while (true)
            {
                int currentGen = Volatile.Read(ref _dispatchGen);
                if (currentGen == lastGen)
                {
                    spinner.SpinOnce(-1);
                    continue;
                }

                spinner.Reset();
                lastGen = currentGen;
                JobMode mode = _mode;
                if (mode == JobMode.Shutdown)
                    return;

                int startEpoch = Volatile.Read(ref _barrierEpoch);
                ExecuteJob(workerId, mode, startEpoch);
                Interlocked.Decrement(ref _workersActive);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void BarrierWait(ref int localEpoch, Action? serialAction = null)
        {
            int targetEpoch = localEpoch + 1;
            localEpoch = targetEpoch;

            if (Interlocked.Decrement(ref _barrierRemaining) == 0)
            {
                serialAction?.Invoke();
                _barrierRemaining = _threadCount;
                Volatile.Write(ref _barrierEpoch, targetEpoch);
            }
            else
            {
                var spinner = new SpinWait();
                while (Volatile.Read(ref _barrierEpoch) < targetEpoch)
                    spinner.SpinOnce(-1);
            }
        }

        private void PreparePivotRow(int k)
        {
            int n = _n;
            double* wPtr = _wPtr;
            double* invPtr = _invPtr;

            int pivotRow = k;
            double maxAbs = Math.Abs(wPtr[(long)k * n + k]);
            for (int r = k + 1; r < n; r++)
            {
                double val = Math.Abs(wPtr[(long)r * n + k]);
                if (val > maxAbs)
                {
                    maxAbs = val;
                    pivotRow = r;
                }
            }
            if (maxAbs < 1e-15)
                throw new InvalidOperationException($"Singular Jacobian at column {k}.");

            if (pivotRow != k)
            {
                SwapRows(wPtr, k, pivotRow, n);
                SwapRows(invPtr, k, pivotRow, n);
            }

            double* wPivot = wPtr + (long)k * n;
            double* invPivot = invPtr + (long)k * n;
            double invDiag = 1.0 / wPivot[k];
            wPivot[k] = 1.0;
            ScaleRowSimd(wPivot, invDiag, k + 1, n);
            ScaleRowSimd(invPivot, invDiag, 0, n);
        }

        private void ExecuteJob(int workerId, JobMode mode, int localEpoch)
        {
            int startRow = _rowStarts[workerId];
            int endRow = _rowEnds[workerId];
            int n = _n;
            double gamma = _gamma;

            if (mode == JobMode.DenseDirect)
            {
                double* aPtr = _aPtr;
                double* bPtr = _bPtr;
                double* xPtr = _xPtr;
                double* wPtr = _wPtr;
                double* invPtr = _invPtr;
                double* fPtr = _fOrRhsPtr;

                // Stage 1: Parallel Jacobian W(X^(0)) & Identity initialization
                for (int i = startRow; i < endRow; i++)
                {
                    long rowOff = (long)i * n;
                    Buffer.MemoryCopy(aPtr + rowOff, wPtr + rowOff, (long)n * sizeof(double), (long)n * sizeof(double));
                    wPtr[rowOff + i] += NonlinearDerivative(xPtr[i], gamma);
                    invPtr[rowOff + i] = 1.0;
                }

                // Barrier + prepare pivot row 0
                BarrierWait(ref localEpoch, () => PreparePivotRow(0));

                // Stage 2: Parallel Gauss-Jordan inversion
                for (int k = 0; k < n; k++)
                {
                    double* wPivot = wPtr + (long)k * n;
                    double* invPivot = invPtr + (long)k * n;

                    for (int i = startRow; i < endRow; i++)
                    {
                        if (i == k) continue;
                        double* wRow = wPtr + (long)i * n;
                        double factor = wRow[k];
                        if (factor == 0.0) continue;
                        wRow[k] = 0.0;
                        EliminateRowSimd(wRow, wPivot, factor, k + 1, n);
                        EliminateRowSimd(invPtr + (long)i * n, invPivot, factor, 0, n);
                    }

                    int nextK = k + 1;
                    if (nextK < n)
                        BarrierWait(ref localEpoch, () => PreparePivotRow(nextK));
                    else
                        BarrierWait(ref localEpoch);
                }

                // Stage 3: Parallel Modified Newton iterations
                while (!_outerDone)
                {
                    // Phase 3a: Parallel F(X^(m)) evaluation
                    for (int i = startRow; i < endRow; i++)
                    {
                        double xi = xPtr[i];
                        fPtr[i] = DotProduct(aPtr + (long)i * n, xPtr, n) + NonlinearTerm(xi, gamma) - bPtr[i];
                    }
                    BarrierWait(ref localEpoch);

                    // Phase 3b: Parallel dX = -W0^{-1}*F and X += dX
                    double localMax = 0.0;
                    for (int i = startRow; i < endRow; i++)
                    {
                        double dx = -DotProduct(invPtr + (long)i * n, fPtr, n);
                        xPtr[i] += dx;
                        double adx = Math.Abs(dx);
                        if (adx > localMax) localMax = adx;
                    }
                    _localMax[workerId].Value = localMax;

                    BarrierWait(ref localEpoch, () =>
                    {
                        double globalMax = 0.0;
                        for (int r = 0; r < _threadCount; r++)
                        {
                            double v = _localMax[r].Value;
                            if (v > globalMax) globalMax = v;
                        }
                        _outerIter++;
                        _finalMaxStep = globalMax;
                        if (globalMax < _epsilon)
                        {
                            _converged = true;
                            _outerDone = true;
                        }
                        else if (_outerIter >= _maxOuter)
                        {
                            _converged = false;
                            _outerDone = true;
                        }
                    });
                }
            }
            else if (mode == JobMode.DenseCombined)
            {
                double* aPtr = _aPtr;
                double* bPtr = _bPtr;
                double* xPtr = _xPtr;
                double* wPtr = _wPtr;
                double* invDiag = _invDiagPtr;
                double* rhsPtr = _fOrRhsPtr;

                // Stage 1: Parallel build of W0 = W(X^(0)) and invDiagW0
                for (int i = startRow; i < endRow; i++)
                {
                    long rowOff = (long)i * n;
                    Buffer.MemoryCopy(aPtr + rowOff, wPtr + rowOff, (long)n * sizeof(double), (long)n * sizeof(double));
                    double diag = wPtr[rowOff + i] + NonlinearDerivative(xPtr[i], gamma);
                    wPtr[rowOff + i] = diag;
                    invDiag[i] = 1.0 / diag;
                }
                BarrierWait(ref localEpoch);

                // Stage 2: Outer Modified Newton loop + Inner Jacobi loop
                while (!_outerDone)
                {
                    // Evaluate RHS = -F(X^(m)) and zero dxOld in parallel
                    double* initDxOld = _dxOld;
                    for (int i = startRow; i < endRow; i++)
                    {
                        double xi = xPtr[i];
                        rhsPtr[i] = -(DotProduct(aPtr + (long)i * n, xPtr, n) + NonlinearTerm(xi, gamma) - bPtr[i]);
                        initDxOld[i] = 0.0;
                    }
                    BarrierWait(ref localEpoch, () => _innerDone = false);

                    // Inner Parallel Jacobi loop solving W0 * dX = RHS
                    int innerIter = 0;
                    while (!_innerDone)
                    {
                        double* dxOld = _dxOld;
                        double* dxNew = _dxNew;
                        double localDiff = 0.0;

                        for (int i = startRow; i < endRow; i++)
                        {
                            double* wRow = wPtr + (long)i * n;
                            double sum = DotProductRange(wRow, dxOld, 0, i)
                                       + DotProductRange(wRow, dxOld, i + 1, n);
                            double val = (rhsPtr[i] - sum) * invDiag[i];
                            dxNew[i] = val;
                            double diff = Math.Abs(val - dxOld[i]);
                            if (diff > localDiff) localDiff = diff;
                        }
                        _localMax[workerId].Value = localDiff;
                        innerIter++;

                        BarrierWait(ref localEpoch, () =>
                        {
                            double gDiff = 0.0;
                            for (int r = 0; r < _threadCount; r++)
                            {
                                double v = _localMax[r].Value;
                                if (v > gDiff) gDiff = v;
                            }
                            double* tmp = _dxOld;
                            _dxOld = _dxNew;
                            _dxNew = tmp;
                            _totalInner++;

                            if (gDiff < _innerEpsilon || innerIter >= _maxInner)
                                _innerDone = true;
                        });
                    }

                    // Update X += dX and check outer stopping criterion
                    double* finalDx = _dxOld;
                    double localStep = 0.0;
                    for (int i = startRow; i < endRow; i++)
                    {
                        double dx = finalDx[i];
                        xPtr[i] += dx;
                        double adx = Math.Abs(dx);
                        if (adx > localStep) localStep = adx;
                    }
                    _localMax[workerId].Value = localStep;

                    BarrierWait(ref localEpoch, () =>
                    {
                        double gStep = 0.0;
                        for (int r = 0; r < _threadCount; r++)
                        {
                            double v = _localMax[r].Value;
                            if (v > gStep) gStep = v;
                        }
                        _outerIter++;
                        _finalMaxStep = gStep;
                        if (gStep < _epsilon)
                        {
                            _converged = true;
                            _outerDone = true;
                        }
                        else if (_outerIter >= _maxOuter)
                        {
                            _converged = false;
                            _outerDone = true;
                        }
                    });
                }
            }
            else if (mode == JobMode.SparseCombined)
            {
                int* rowPtr = _csrRowPtr;
                int* colIdx = _csrColIdx;
                double* values = _csrValues;
                double* aDiag = _aDiagPtr;
                double* bPtr = _bPtr;
                double* xPtr = _xPtr;
                double* invDiag = _invDiagPtr;
                double* rhsPtr = _fOrRhsPtr;

                // Stage 1: Parallel build of Jacobian diagonal at X^(0)
                for (int i = startRow; i < endRow; i++)
                {
                    invDiag[i] = 1.0 / (aDiag[i] + NonlinearDerivative(xPtr[i], gamma));
                }
                BarrierWait(ref localEpoch);

                // Stage 2: Outer Modified Newton + Inner Sparse CSR Jacobi
                while (!_outerDone)
                {
                    double* initDxOld = _dxOld;
                    for (int i = startRow; i < endRow; i++)
                    {
                        double ax = 0.0;
                        int s = rowPtr[i];
                        int e = rowPtr[i + 1];
                        for (int idx = s; idx < e; idx++)
                            ax += values[idx] * xPtr[colIdx[idx]];

                        rhsPtr[i] = -(ax + NonlinearTerm(xPtr[i], gamma) - bPtr[i]);
                        initDxOld[i] = 0.0;
                    }
                    BarrierWait(ref localEpoch, () => _innerDone = false);

                    int innerIter = 0;
                    while (!_innerDone)
                    {
                        double* dxOld = _dxOld;
                        double* dxNew = _dxNew;
                        double localDiff = 0.0;

                        for (int i = startRow; i < endRow; i++)
                        {
                            double sum = 0.0;
                            int s = rowPtr[i];
                            int e = rowPtr[i + 1];
                            for (int idx = s; idx < e; idx++)
                            {
                                int col = colIdx[idx];
                                if (col != i)
                                    sum += values[idx] * dxOld[col];
                            }

                            double val = (rhsPtr[i] - sum) * invDiag[i];
                            dxNew[i] = val;
                            double diff = Math.Abs(val - dxOld[i]);
                            if (diff > localDiff) localDiff = diff;
                        }
                        _localMax[workerId].Value = localDiff;
                        innerIter++;

                        BarrierWait(ref localEpoch, () =>
                        {
                            double gDiff = 0.0;
                            for (int r = 0; r < _threadCount; r++)
                            {
                                double v = _localMax[r].Value;
                                if (v > gDiff) gDiff = v;
                            }
                            double* tmp = _dxOld;
                            _dxOld = _dxNew;
                            _dxNew = tmp;
                            _totalInner++;

                            if (gDiff < _innerEpsilon || innerIter >= _maxInner)
                                _innerDone = true;
                        });
                    }

                    double* finalDx = _dxOld;
                    double localStep = 0.0;
                    for (int i = startRow; i < endRow; i++)
                    {
                        double dx = finalDx[i];
                        xPtr[i] += dx;
                        double adx = Math.Abs(dx);
                        if (adx > localStep) localStep = adx;
                    }
                    _localMax[workerId].Value = localStep;

                    BarrierWait(ref localEpoch, () =>
                    {
                        double gStep = 0.0;
                        for (int r = 0; r < _threadCount; r++)
                        {
                            double v = _localMax[r].Value;
                            if (v > gStep) gStep = v;
                        }
                        _outerIter++;
                        _finalMaxStep = gStep;
                        if (gStep < _epsilon)
                        {
                            _converged = true;
                            _outerDone = true;
                        }
                        else if (_outerIter >= _maxOuter)
                        {
                            _converged = false;
                            _outerDone = true;
                        }
                    });
                }
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _mode = JobMode.Shutdown;
            Interlocked.Increment(ref _dispatchGen);
            foreach (var w in _workers)
            {
                if (w.IsAlive) w.Join(1000);
            }
        }
    }
}
