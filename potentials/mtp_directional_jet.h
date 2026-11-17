#pragma once

// Two fixed coordinate directions, shared by CPU and CUDA. No parameter
// dimension or coordinate Jacobian is stored in these four scalar channels.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GPML_JET_HD __host__ __device__
#else
#define GPML_JET_HD
#endif
namespace Potentials::MTPDirectional
{
struct Jet
{
    double value = 0., v = 0., u = 0., uv = 0.;

    GPML_JET_HD Jet &operator+=(const Jet &b)
    {
        value += b.value;
        v += b.v;
        u += b.u;
        uv += b.uv;
        return *this;
    }
};

GPML_JET_HD inline Jet operator*(const Jet &a, const Jet &b)
{
    return {a.value * b.value, a.v * b.value + a.value * b.v, a.u * b.value + a.value * b.u,
            a.uv * b.value + a.v * b.u + a.u * b.v + a.value * b.uv};
}

GPML_JET_HD inline Jet operator*(double a, const Jet &b)
{
    return {a * b.value, a * b.v, a * b.u, a * b.uv};
}

// Transpose of multiplication by b, not multiplication of two adjoints.
GPML_JET_HD inline Jet pullback(const Jet &adj, const Jet &b)
{
    return {adj.value * b.value + adj.v * b.v + adj.u * b.u + adj.uv * b.uv,
            adj.v * b.value + adj.uv * b.u, adj.u * b.value + adj.uv * b.v, adj.uv * b.value};
}

GPML_JET_HD inline double dot(const Jet &a, const Jet &b)
{
    return a.value * b.value + a.v * b.v + a.u * b.u + a.uv * b.uv;
}

GPML_JET_HD inline Jet compose(double f, double df, double ddf, const Jet &r)
{
    return {f, df * r.v, df * r.u, ddf * r.v * r.u + df * r.uv};
}

GPML_JET_HD inline Jet power(Jet x, int n)
{
    Jet result{1., 0., 0., 0.};
    for (int i = 0; i < n; ++i)
        result = result * x;
    return result;
}

// f(r) * r^(-nu) * x^ax * y^ay * z^az. Polynomial derivatives
// never divide by a Cartesian component, including on an axis.
GPML_JET_HD inline Jet basic(const double *r, const double *v, const double *u, double distance,
                             int ax, int ay, int az, double f, double df, double ddf)
{
    const double inv = 1. / distance;
    double rv = 0., ru = 0., vu = 0.;
    for (int a = 0; a < 3; ++a)
    {
        rv += r[a] * v[a] * inv;
        ru += r[a] * u[a] * inv;
        vu += v[a] * u[a];
    }
    const Jet radius{distance, rv, ru, (vu - rv * ru) * inv};
    const int nu = ax + ay + az;
    double rn = 1.;
    for (int i = 0; i < nu; ++i)
        rn *= inv;
    const Jet radial = compose(f, df, ddf, radius) *
                       compose(rn, -nu * rn * inv, double(nu) * (nu + 1.) * rn * inv * inv, radius);
    return radial * power({r[0], v[0], u[0], 0.}, ax) * power({r[1], v[1], u[1], 0.}, ay) *
           power({r[2], v[2], u[2], 0.}, az);
}
} // namespace Potentials::MTPDirectional

#undef GPML_JET_HD
