"""Primorial Sprint: fast prime factorization for up to 128 integers < 2^62.

Strategy:
  * Strip small prime factors (<= 1000) with one gcd against their primorial,
    computed in C, instead of a Python trial-division loop.
  * Perfect-square check via math.isqrt and a float cube-root check
    (prime squares/cubes would otherwise be slow for rho).
  * Deterministic Miller-Rabin: first-prime base sets below their proven
    strong-pseudoprime thresholds, Sinclair's 7-base set above them
    (valid for all n < 2^64).
  * Pollard-Brent rho with batched gcd (batch 128) for the hard remainder.
  * Duplicate inputs are cached.
"""

import os
import sys
from math import gcd, isqrt, prod


def _primes_upto(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i, v in enumerate(sieve) if v]


_SMALL_PRIMES = _primes_upto(1000)
_PRIMORIAL = prod(_SMALL_PRIMES)

# (exclusive upper bound, Miller-Rabin bases) -- deterministic tiers.
_MR_TIERS = (
    (3_215_031_751, (2, 3, 5, 7)),
    (2_152_302_898_747, (2, 3, 5, 7, 11)),
    (3_474_749_660_383, (2, 3, 5, 7, 11, 13)),
    (341_550_071_728_321, (2, 3, 5, 7, 11, 13, 17)),
)
_MR_BIG = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    """Deterministic Miller-Rabin for n < 2^64; n odd, no factor <= 1000."""
    bases = _MR_BIG
    for bound, tier in _MR_TIERS:
        if n < bound:
            bases = tier
            break
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    nm1 = n - 1
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == nm1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == nm1:
                break
        else:
            return False
    return True


def _rho(n):
    """Pollard-Brent rho: return a nontrivial factor of composite n.

    Inner loops are unrolled and the batch product q is reduced mod n only
    every 8 steps; both measured a few percent faster than the plain form.
    """
    c = 1
    while True:
        y = 2
        r = 1
        g = 1
        while g == 1:
            x = y
            i = r
            while i >= 4:
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                i -= 4
            while i:
                y = (y * y + c) % n
                i -= 1
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                m = 128 if r - k > 128 else r - k
                k += m
                while m >= 8:
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    m -= 8
                while m:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    m -= 1
                g = gcd(q, n)
            r <<= 1
        if g == n:
            # Backtrack one step at a time to isolate the factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
            if g == n:
                c += 1
                continue
        return g


def _factorize(n):
    """Sorted list of prime factors of n (2 <= n < 2^62), with repeats."""
    out = []
    stack = [n]
    primes = _SMALL_PRIMES
    primorial = _PRIMORIAL
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        g = gcd(m, primorial)
        if g > 1:
            for p in primes:
                if g == 1:
                    break
                if p * p > g:
                    # Remaining g is itself prime.
                    while m % g == 0:
                        out.append(g)
                        m //= g
                    g = 1
                    break
                if g % p == 0:
                    while m % p == 0:
                        out.append(p)
                        m //= p
                    while g % p == 0:
                        g //= p
        if m == 1:
            continue
        if m < 1_000_000:
            # No factor <= 1000 remains and m < 1000^2, so m is prime.
            out.append(m)
            continue
        r = isqrt(m)
        if r * r == m:
            stack.append(r)
            stack.append(r)
            continue
        r = round(m ** (1 / 3))
        if r * r * r == m:
            stack.append(r)
            stack.append(r)
            stack.append(r)
            continue
        if _is_prime(m):
            out.append(m)
            continue
        d = _rho(m)
        stack.append(d)
        stack.append(m // d)
    out.sort()
    return out


def main():
    if os.path.isdir("/input"):
        names = os.listdir("/input")
        name = names[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
    else:
        name = None
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    count = nums[0]
    cache = {}
    lines = []
    for x in nums[1 : 1 + count]:
        line = cache.get(x)
        if line is None:
            line = " ".join(map(str, _factorize(x)))
            cache[x] = line
        lines.append(line)
    text = "\n".join(lines) + "\n"
    if name is not None:
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        with open(os.path.join("/output", out_name), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
