using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace Lab3_ModifiedNewton;

public record NewtonBenchmarkEntry(
    string Variant,
    int Size,
    int Threads,
    int OuterIterations,
    int TotalInnerIterations,
    double SeqTimeMs,
    double ParTimeMs,
    double Speedup,
    double KarpFlattG,
    double GustafsonSpeedup,
    double EfficiencyPercent,
    double MaxError,
    double ResidualSeq,
    double ResidualPar);

internal static class Program
{
    private const double Gamma = 0.5;
    private const double Epsilon = 1e-10;
    private const double InnerEpsilon = 1e-12;

    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

        string bmpPath = args.Length > 0
            ? args[0]
            : Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "data", "source_photo.bmp");

        if (!File.Exists(bmpPath))
            throw new FileNotFoundException("BMP source image not found.", bmpPath);

        int threads = args.Length > 1 && int.TryParse(args[1], out int pArg) ? pArg : Environment.ProcessorCount;

        Console.WriteLine("=== Lab 3 Task 2(b) & 3-4: Sequential & Parallel Modified Newton SNAE Solver ===");
        Console.WriteLine($"System: f_i(X) = sum_j(a_ij * x_j) + {Gamma}*(sin(x_i) + 0.25*x_i^3) - b_i = 0");
        Console.WriteLine($"Source image: {Path.GetFullPath(bmpPath)}");
        Console.WriteLine($"Threads p = {threads} | Outer eps = {Epsilon:E0} | Inner Jacobi eps = {InnerEpsilon:E0}\n");

        var builder = NonlinearSystemBuilder.LoadFromBmp(bmpPath);
        var results = new List<NewtonBenchmarkEntry>();

        using var engine = new ModifiedNewtonSolvers.ParallelModifiedNewtonEngine(threads);
        RunWarmup(builder, engine);

        // 1. Dense Direct Modified Newton (W0^{-1} via Gauss-Jordan)
        int[] denseDirectSizes = [50, 100, 150, 200, 250, 300, 500, 1000];
        Console.WriteLine($"--- 1. DENSE MODIFIED NEWTON (Direct W0^-1 via Gauss-Jordan, p = {threads}) ---");
        PrintHeader();
        foreach (int n in denseDirectSizes)
        {
            int repeats = n switch { <= 100 => 15, <= 250 => 8, <= 500 => 5, _ => 3 };
            var e = BenchmarkDenseDirect(builder, engine, n, repeats);
            results.Add(e);
            PrintRow(e);
        }

        // 2. Dense Combined Modified Newton + Jacobi (2b + 1a)
        int[] denseCombSizes = [50, 100, 150, 200, 250, 300, 500, 1000, 1500];
        Console.WriteLine($"\n--- 2. DENSE COMBINED MODIFIED NEWTON + JACOBI (2b + 1a, p = {threads}) ---");
        PrintHeader();
        foreach (int n in denseCombSizes)
        {
            int repeats = n switch { <= 150 => 15, <= 500 => 8, <= 1000 => 5, _ => 3 };
            var e = BenchmarkDenseCombined(builder, engine, n, repeats);
            results.Add(e);
            PrintRow(e);
        }

        // 3. Sparse CSR (k=3) Combined Modified Newton + Jacobi (2b + 1a)
        int[] sparseSizes = [50, 100, 150, 200, 250, 300, 500, 1000, 10000, 50000, 100000];
        Console.WriteLine($"\n--- 3. SPARSE CSR (k = 3) COMBINED MODIFIED NEWTON + JACOBI (2b + 1a, p = {threads}) ---");
        PrintHeader();
        foreach (int n in sparseSizes)
        {
            int repeats = n switch { <= 500 => 20, <= 1000 => 15, <= 10000 => 8, _ => 4 };
            var e = BenchmarkSparseCombined(builder, engine, n, bandwidthK: 3, repeats);
            results.Add(e);
            PrintRow(e);
        }

        string outDir = Path.Combine(Directory.GetCurrentDirectory(), "results");
        Directory.CreateDirectory(outDir);
        string jsonPath = Path.Combine(outDir, "newton_benchmark_results.json");
        File.WriteAllText(jsonPath, JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"\nSaved benchmark results to: {jsonPath}");
    }

    private static void RunWarmup(NonlinearSystemBuilder builder, ModifiedNewtonSolvers.ParallelModifiedNewtonEngine engine)
    {
        var (ad, bd) = builder.BuildDenseSystem(120, Gamma);
        using var _ad = ad;
        using var _bd = bd;
        using var xs = new NativeArray<double>(120);
        using var xp = new NativeArray<double>(120);

        for (int w = 0; w < 2; w++)
        {
            ModifiedNewtonSolvers.SolveDenseDirectSequential(ad, bd, xs, 120, Gamma, Epsilon);
            engine.SolveDenseDirect(ad, bd, xp, 120, Gamma, Epsilon);
            ModifiedNewtonSolvers.SolveDenseCombinedSequential(ad, bd, xs, 120, Gamma, Epsilon, InnerEpsilon);
            engine.SolveDenseCombined(ad, bd, xp, 120, Gamma, Epsilon, InnerEpsilon);
        }

        var (asp, bsp) = builder.BuildSparseBandedSystem(500, 3, Gamma);
        using var _asp = asp;
        using var _bsp = bsp;
        using var xss = new NativeArray<double>(500);
        using var xsp = new NativeArray<double>(500);
        for (int w = 0; w < 2; w++)
        {
            ModifiedNewtonSolvers.SolveSparseCombinedSequential(asp, bsp, xss, Gamma, Epsilon, InnerEpsilon);
            engine.SolveSparseCombined(asp, bsp, xsp, Gamma, Epsilon, InnerEpsilon);
        }
    }

    private static NewtonBenchmarkEntry BenchmarkDenseDirect(
        NonlinearSystemBuilder builder,
        ModifiedNewtonSolvers.ParallelModifiedNewtonEngine engine,
        int n,
        int repeats)
    {
        var (a, b) = builder.BuildDenseSystem(n, Gamma);
        using var _a = a;
        using var _b = b;
        using var xSeq = new NativeArray<double>(n);
        using var xPar = new NativeArray<double>(n);

        var rSeq = ModifiedNewtonSolvers.SolveDenseDirectSequential(a, b, xSeq, n, Gamma, Epsilon);
        var rPar = engine.SolveDenseDirect(a, b, xPar, n, Gamma, Epsilon);
        if (!rSeq.Converged || !rPar.Converged)
            throw new InvalidOperationException($"DenseDirect did not converge at N={n}");

        double[] tSeqArr = new double[repeats];
        double[] tParArr = new double[repeats];
        var sw = new Stopwatch();

        for (int r = 0; r < repeats; r++)
        {
            sw.Restart();
            ModifiedNewtonSolvers.SolveDenseDirectSequential(a, b, xSeq, n, Gamma, Epsilon);
            sw.Stop();
            tSeqArr[r] = sw.Elapsed.TotalMilliseconds;

            sw.Restart();
            engine.SolveDenseDirect(a, b, xPar, n, Gamma, Epsilon);
            sw.Stop();
            tParArr[r] = sw.Elapsed.TotalMilliseconds;
        }

        double resSeq = ModifiedNewtonSolvers.ComputeDenseResidual(a, b, xSeq, n, Gamma);
        double resPar = ModifiedNewtonSolvers.ComputeDenseResidual(a, b, xPar, n, Gamma);
        double maxErr = ModifiedNewtonSolvers.ComputeMaxAbsoluteError(xSeq, xPar, n);

        return MakeEntry("Dense_DirectInv", n, engine.ThreadCount, rSeq.OuterIterations, 0,
            Median(tSeqArr), Median(tParArr), maxErr, resSeq, resPar);
    }

    private static NewtonBenchmarkEntry BenchmarkDenseCombined(
        NonlinearSystemBuilder builder,
        ModifiedNewtonSolvers.ParallelModifiedNewtonEngine engine,
        int n,
        int repeats)
    {
        var (a, b) = builder.BuildDenseSystem(n, Gamma);
        using var _a = a;
        using var _b = b;
        using var xSeq = new NativeArray<double>(n);
        using var xPar = new NativeArray<double>(n);

        var rSeq = ModifiedNewtonSolvers.SolveDenseCombinedSequential(a, b, xSeq, n, Gamma, Epsilon, InnerEpsilon);
        var rPar = engine.SolveDenseCombined(a, b, xPar, n, Gamma, Epsilon, InnerEpsilon);
        if (!rSeq.Converged || !rPar.Converged)
            throw new InvalidOperationException($"DenseCombined did not converge at N={n}");

        double[] tSeqArr = new double[repeats];
        double[] tParArr = new double[repeats];
        var sw = new Stopwatch();

        for (int r = 0; r < repeats; r++)
        {
            sw.Restart();
            ModifiedNewtonSolvers.SolveDenseCombinedSequential(a, b, xSeq, n, Gamma, Epsilon, InnerEpsilon);
            sw.Stop();
            tSeqArr[r] = sw.Elapsed.TotalMilliseconds;

            sw.Restart();
            engine.SolveDenseCombined(a, b, xPar, n, Gamma, Epsilon, InnerEpsilon);
            sw.Stop();
            tParArr[r] = sw.Elapsed.TotalMilliseconds;
        }

        double resSeq = ModifiedNewtonSolvers.ComputeDenseResidual(a, b, xSeq, n, Gamma);
        double resPar = ModifiedNewtonSolvers.ComputeDenseResidual(a, b, xPar, n, Gamma);
        double maxErr = ModifiedNewtonSolvers.ComputeMaxAbsoluteError(xSeq, xPar, n);

        return MakeEntry("Dense_NewtonJacobi", n, engine.ThreadCount, rSeq.OuterIterations, rSeq.TotalInnerIterations,
            Median(tSeqArr), Median(tParArr), maxErr, resSeq, resPar);
    }

    private static NewtonBenchmarkEntry BenchmarkSparseCombined(
        NonlinearSystemBuilder builder,
        ModifiedNewtonSolvers.ParallelModifiedNewtonEngine engine,
        int n,
        int bandwidthK,
        int repeats)
    {
        var (a, b) = builder.BuildSparseBandedSystem(n, bandwidthK, Gamma);
        using var _a = a;
        using var _b = b;
        using var xSeq = new NativeArray<double>(n);
        using var xPar = new NativeArray<double>(n);

        var rSeq = ModifiedNewtonSolvers.SolveSparseCombinedSequential(a, b, xSeq, Gamma, Epsilon, InnerEpsilon);
        var rPar = engine.SolveSparseCombined(a, b, xPar, Gamma, Epsilon, InnerEpsilon);
        if (!rSeq.Converged || !rPar.Converged)
            throw new InvalidOperationException($"SparseCombined did not converge at N={n}");

        double[] tSeqArr = new double[repeats];
        double[] tParArr = new double[repeats];
        var sw = new Stopwatch();

        for (int r = 0; r < repeats; r++)
        {
            sw.Restart();
            ModifiedNewtonSolvers.SolveSparseCombinedSequential(a, b, xSeq, Gamma, Epsilon, InnerEpsilon);
            sw.Stop();
            tSeqArr[r] = sw.Elapsed.TotalMilliseconds;

            sw.Restart();
            engine.SolveSparseCombined(a, b, xPar, Gamma, Epsilon, InnerEpsilon);
            sw.Stop();
            tParArr[r] = sw.Elapsed.TotalMilliseconds;
        }

        double resSeq = ModifiedNewtonSolvers.ComputeSparseResidual(a, b, xSeq, Gamma);
        double resPar = ModifiedNewtonSolvers.ComputeSparseResidual(a, b, xPar, Gamma);
        double maxErr = ModifiedNewtonSolvers.ComputeMaxAbsoluteError(xSeq, xPar, n);

        return MakeEntry($"Sparse_k{bandwidthK}_NewtonJacobi", n, engine.ThreadCount, rSeq.OuterIterations, rSeq.TotalInnerIterations,
            Median(tSeqArr), Median(tParArr), maxErr, resSeq, resPar);
    }

    private static NewtonBenchmarkEntry MakeEntry(
        string variant,
        int n,
        int p,
        int outerIter,
        int innerIter,
        double tSeq,
        double tPar,
        double maxErr,
        double resSeq,
        double resPar)
    {
        double s = tSeq / tPar;
        double g = (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p);
        double gust = g + (1.0 - g) * p;
        double eff = (s / p) * 100.0;
        return new NewtonBenchmarkEntry(variant, n, p, outerIter, innerIter, tSeq, tPar, s, g, gust, eff, maxErr, resSeq, resPar);
    }

    private static double Median(double[] values)
    {
        Array.Sort(values);
        int mid = values.Length / 2;
        return values.Length % 2 == 1 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
    }

    private static void PrintHeader()
    {
        Console.WriteLine($"{"N",7} | {"Out",3} | {"Inn",4} | {"T1 (ms)",10} | {"Tp (ms)",10} | {"S=T1/Tp",7} | {"g (KF)",8} | {"Sp(Gust)",8} | {"Ep (%)",7} | {"dMax",9} | {"||F(X)||",9}");
        Console.WriteLine(new string('-', 114));
    }

    private static void PrintRow(NewtonBenchmarkEntry e)
    {
        Console.WriteLine($"{e.Size,7} | {e.OuterIterations,3} | {e.TotalInnerIterations,4} | {e.SeqTimeMs,10:F4} | {e.ParTimeMs,10:F4} | {e.Speedup,7:F4} | {e.KarpFlattG * 100,7:F2}% | {e.GustafsonSpeedup,8:F4} | {e.EfficiencyPercent,6:F2}% | {e.MaxError,9:E2} | {e.ResidualPar,9:E2}");
    }
}
