using System.Runtime.InteropServices;

namespace Lab3_ModifiedNewton;

/// <summary>
/// Unmanaged 64-byte cache-line aligned array with Span access.
/// </summary>
public sealed unsafe class NativeArray<T> : IDisposable where T : unmanaged
{
    private T* _ptr;
    private readonly int _length;
    private bool _disposed;

    public NativeArray(int length, bool zeroInit = false)
    {
        if (length <= 0)
            throw new ArgumentOutOfRangeException(nameof(length));

        _length = length;
        nuint byteCount = (nuint)length * (nuint)sizeof(T);
        _ptr = (T*)NativeMemory.AlignedAlloc(byteCount, 64);

        if (zeroInit)
        {
            NativeMemory.Clear(_ptr, byteCount);
        }
    }

    public int Length => _length;
    public T* Pointer => _ptr;

    public Span<T> AsSpan() => new(_ptr, _length);

    public ref T this[int index] => ref _ptr[index];

    public void Clear()
    {
        NativeMemory.Clear(_ptr, (nuint)_length * (nuint)sizeof(T));
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            if (_ptr != null)
            {
                NativeMemory.AlignedFree(_ptr);
                _ptr = null;
            }
            _disposed = true;
        }
        GC.SuppressFinalize(this);
    }

    ~NativeArray() => Dispose();
}
