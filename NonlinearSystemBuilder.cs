namespace Lab3_ModifiedNewton;

public sealed class SparseCsrMatrix : IDisposable
{
    public int N { get; }
    public int NonZeroCount { get; }
    public NativeArray<int> RowPtr { get; }
    public NativeArray<int> ColIndices { get; }
    public NativeArray<double> Values { get; }
    public NativeArray<double> Diagonal { get; }

    public SparseCsrMatrix(
        int n,
        int nonZeroCount,
        NativeArray<int> rowPtr,
        NativeArray<int> colIndices,
        NativeArray<double> values,
        NativeArray<double> diagonal)
    {
        N = n;
        NonZeroCount = nonZeroCount;
        RowPtr = rowPtr;
        ColIndices = colIndices;
        Values = values;
        Diagonal = diagonal;
    }

    public void Dispose()
    {
        RowPtr.Dispose();
        ColIndices.Dispose();
        Values.Dispose();
        Diagonal.Dispose();
    }
}

/// <summary>
/// Scalable System of Nonlinear Algebraic Equations (SNAE):
///   f_i(x_1, ..., x_n) = sum_{j=1..n} a_{ij} * x_j + gamma * (sin(x_i) + 0.25 * x_i^3) - b_i = 0
/// where A and B are sourced from the blue channel of a BMP image, normalized so that
/// A is strictly diagonally dominant and x* ~ O(1) with a substantial nonlinear contribution.
/// </summary>
public sealed class NonlinearSystemBuilder
{
    public int Width { get; }
    public int Height { get; }
    public byte[] Blue { get; }

    private NonlinearSystemBuilder(int width, int height, byte[] blue)
    {
        Width = width;
        Height = height;
        Blue = blue;
    }

    public static NonlinearSystemBuilder LoadFromBmp(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs);

        ushort signature = br.ReadUInt16();
        if (signature != 0x4D42)
            throw new InvalidDataException("Unsupported file format. Expected uncompressed BMP.");

        br.ReadUInt32();
        br.ReadUInt32();
        uint dataOffset = br.ReadUInt32();

        uint headerSize = br.ReadUInt32();
        if (headerSize < 40)
            throw new InvalidDataException("Unsupported BMP DIB header.");

        int width = br.ReadInt32();
        int rawHeight = br.ReadInt32();
        bool topDown = rawHeight < 0;
        int height = Math.Abs(rawHeight);

        br.ReadUInt16();
        ushort bitsPerPixel = br.ReadUInt16();
        uint compression = br.ReadUInt32();

        if (compression != 0 || (bitsPerPixel != 24 && bitsPerPixel != 32))
            throw new InvalidDataException($"Expected 24-bit or 32-bit uncompressed BMP, got {bitsPerPixel}-bit.");

        int bytesPerPixel = bitsPerPixel / 8;
        int stride = ((width * bytesPerPixel) + 3) & ~3;

        byte[] blue = new byte[width * height];
        byte[] rowBuf = new byte[stride];

        fs.Seek(dataOffset, SeekOrigin.Begin);
        for (int row = 0; row < height; row++)
        {
            int read = fs.Read(rowBuf, 0, stride);
            if (read < width * bytesPerPixel)
                throw new EndOfStreamException("Unexpected end of BMP pixel data.");

            int dstY = topDown ? row : (height - 1 - row);
            int dstOffset = dstY * width;

            for (int x = 0; x < width; x++)
            {
                blue[dstOffset + x] = rowBuf[x * bytesPerPixel];
            }
        }

        return new NonlinearSystemBuilder(width, height, blue);
    }

    private byte GetPixel(int row, int col) => Blue[(row % Height) * Width + (col % Width)];

    /// <summary>
    /// Builds dense A (N x N) and B (N) for F(X) = A*X + gamma*(sin(X) + 0.25*X^3) - B = 0.
    /// Off-diagonal entries are scaled by 1/N so sum_{j!=i} |a_{ij}| ~ 0.5, a_{ii} ~ 2.0..2.5,
    /// ensuring strict diagonal dominance of W(X) and O(1) roots with strong nonlinearity.
    /// </summary>
    public (NativeArray<double> A, NativeArray<double> B) BuildDenseSystem(int n, double gamma = 0.5)
    {
        var a = new NativeArray<double>(n * n);
        var b = new NativeArray<double>(n);

        var aSpan = a.AsSpan();
        var bSpan = b.AsSpan();
        double invN = 1.0 / n;

        for (int i = 0; i < n; i++)
        {
            double offDiagSum = 0.0;
            int rowOffset = i * n;

            for (int j = 0; j < n; j++)
            {
                if (i == j) continue;
                double val = ((GetPixel(i, j) + 1.0) / 256.0) * invN;
                if (((i + j) & 1) == 1) val = -val;
                aSpan[rowOffset + j] = val;
                offDiagSum += Math.Abs(val);
            }

            double diagPixel = (GetPixel(i, i) + 1.0) / 256.0;
            // Ensures a_ii - gamma > offDiagSum everywhere so W(X) is strictly diagonally dominant
            aSpan[rowOffset + i] = 1.5 * offDiagSum + gamma + 1.2 + 0.5 * diagPixel;

            // RHS chosen so x_i* is in ~[0.6, 1.4] where sin(x) + 0.25*x^3 is strongly nonlinear
            double rhsPixel = (GetPixel(i, (n + i) % Width) + 1.0) / 256.0;
            bSpan[i] = 1.8 + 2.4 * rhsPixel;
        }

        return (a, b);
    }

    /// <summary>
    /// Builds sparse k-diagonal CSR matrix A and vector B for the same nonlinear system.
    /// </summary>
    public (SparseCsrMatrix A, NativeArray<double> B) BuildSparseBandedSystem(int n, int bandwidthK = 3, double gamma = 0.5)
    {
        if (bandwidthK < 3 || bandwidthK % 2 == 0)
            throw new ArgumentException("Bandwidth k must be an odd integer >= 3.", nameof(bandwidthK));

        int halfBand = bandwidthK / 2;
        int totalNnz = 0;
        for (int i = 0; i < n; i++)
        {
            int jStart = Math.Max(0, i - halfBand);
            int jEnd = Math.Min(n - 1, i + halfBand);
            totalNnz += (jEnd - jStart + 1);
        }

        var rowPtr = new NativeArray<int>(n + 1);
        var colIndices = new NativeArray<int>(totalNnz);
        var values = new NativeArray<double>(totalNnz);
        var diag = new NativeArray<double>(n);
        var b = new NativeArray<double>(n);

        var rowPtrSpan = rowPtr.AsSpan();
        var colSpan = colIndices.AsSpan();
        var valSpan = values.AsSpan();
        var diagSpan = diag.AsSpan();
        var bSpan = b.AsSpan();

        int pos = 0;
        for (int i = 0; i < n; i++)
        {
            rowPtrSpan[i] = pos;
            int jStart = Math.Max(0, i - halfBand);
            int jEnd = Math.Min(n - 1, i + halfBand);

            double offDiagSum = 0.0;
            int diagPos = -1;

            for (int j = jStart; j <= jEnd; j++)
            {
                colSpan[pos] = j;
                if (j == i)
                {
                    diagPos = pos;
                    valSpan[pos] = 0.0;
                }
                else
                {
                    double val = ((GetPixel(i, j) + 1.0) / 256.0) * 0.45;
                    if (((i + j) & 1) == 1) val = -val;
                    valSpan[pos] = val;
                    offDiagSum += Math.Abs(val);
                }
                pos++;
            }

            double diagPixel = (GetPixel(i, i) + 1.0) / 256.0;
            double dVal = 1.5 * offDiagSum + gamma + 1.2 + 0.5 * diagPixel;
            valSpan[diagPos] = dVal;
            diagSpan[i] = dVal;

            double rhsPixel = (GetPixel(i, (n + i) % Width) + 1.0) / 256.0;
            bSpan[i] = 1.8 + 2.4 * rhsPixel;
        }
        rowPtrSpan[n] = pos;

        return (new SparseCsrMatrix(n, totalNnz, rowPtr, colIndices, values, diag), b);
    }
}
