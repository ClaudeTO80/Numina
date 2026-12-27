/**
 * @file test_special.cpp
 * @brief Unit tests for the special functions module. No external dependencies.
 *
 * The tests are split by layer so that a failure points at one piece:
 *  1. reference values from mpmath 1.3.0 at 30 digits (independent of this code);
 *  2. closed forms and identities (recurrences, reflection, Legendre relation);
 *  3. domain errors: every documented domain limit returns an error, not a value.
 * Tolerances are relative, with a tiny absolute floor for values near zero.
 */
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>

#include "numina/special.hpp"

namespace {

using numina::special::Result;

int g_checks = 0;
int g_failures = 0;

/// @brief Records a failed check with its location; the test continues.
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

/// @brief Checks that r holds a value within rel * |ref| of ref; reports name otherwise.
void expect_near(const char* name, const Result<double>& r, double ref, double rel) {
    ++g_checks;
    if (!r) {
        ++g_failures;
        std::fprintf(stderr, "%s: unexpected error %d\n", name,
                     static_cast<int>(r.error()));
        return;
    }
    const double err = std::fabs(*r - ref);
    const double tol = rel * std::fabs(ref) + 1e-30;
    if (!(err <= tol)) {
        ++g_failures;
        std::fprintf(stderr, "%s: got %.17g, expected %.17g (error %.3g)\n", name, *r, ref,
                     err);
    }
}

/// @brief Checks that r is an error of the expected kind.
void expect_error(const char* name, const Result<double>& r, numina::special::SpecialError e) {
    ++g_checks;
    if (r || r.error() != e) {
        ++g_failures;
        std::fprintf(stderr, "%s: expected error %d\n", name, static_cast<int>(e));
    }
}

constexpr double kRel = 1e-12;

using namespace numina::special;

// ---------------------------------------------------------------------------
// Layer 1: reference values (mpmath 1.3.0, 30 digits).
// ---------------------------------------------------------------------------

void test_reference_gamma_family() {
    expect_near("digamma 0.5", digamma(0.5), -1.963510026021423479441, kRel);
    expect_near("digamma 1", digamma(1.0), -0.5772156649015328606065, kRel);
    expect_near("digamma 2.5", digamma(2.5), 0.7031566406452431872257, kRel);
    expect_near("digamma 10", digamma(10.0), 2.251752589066721107647, kRel);
    expect_near("digamma 0.01", digamma(0.01), -100.5608854578686724155, kRel);
    expect_near("digamma -0.5", digamma(-0.5), 0.03648997397857652055902, kRel);
    expect_near("digamma -2.3", digamma(-2.3), 3.317323157561822739114, kRel);
    expect_near("digamma 100", digamma(100.0), 4.600161852738087400199, kRel);

    expect_near("gamma_p 0.5 0.3", gamma_p(0.5, 0.3), 0.5614219739190001364777, kRel);
    expect_near("gamma_q 0.5 0.3", gamma_q(0.5, 0.3), 0.4385780260809998635223, kRel);
    expect_near("gamma_p 1 1", gamma_p(1.0, 1.0), 0.6321205588285576784045, kRel);
    expect_near("gamma_q 1 1", gamma_q(1.0, 1.0), 0.3678794411714423215955, kRel);
    expect_near("gamma_p 2.5 2", gamma_p(2.5, 2.0), 0.4505840486472197673942, kRel);
    expect_near("gamma_q 2.5 2", gamma_q(2.5, 2.0), 0.5494159513527802326058, kRel);
    expect_near("gamma_p 5 10", gamma_p(5.0, 10.0), 0.9707473119230389273272, kRel);
    expect_near("gamma_q 5 10", gamma_q(5.0, 10.0), 0.02925268807696107267277, kRel);
    expect_near("gamma_p 10 3", gamma_p(10.0, 3.0), 0.001102488130115479742140, kRel);
    expect_near("gamma_q 10 3", gamma_q(10.0, 3.0), 0.9988975118698845202579, kRel);
    expect_near("gamma_p 0.1 0.01", gamma_p(0.1, 0.01), 0.6626212599544797917192, kRel);
    expect_near("gamma_q 0.1 0.01", gamma_q(0.1, 0.01), 0.3373787400455202082808, kRel);
    expect_near("gamma_p 20 25", gamma_p(20.0, 25.0), 0.8664251659143495943207, kRel);
    expect_near("gamma_q 20 25", gamma_q(20.0, 25.0), 0.1335748340856504056793, kRel);

    expect_near("beta 2 3", beta(2.0, 3.0), 0.08333333333333333333333, kRel);
    expect_near("beta 0.5 0.5", beta(0.5, 0.5), 3.141592653589793238463, kRel);
    expect_near("beta 3.5 1.25", beta(3.5, 1.25), 0.1816143760548654414175, kRel);
}

void test_reference_integrals() {
    expect_near("dawson 0.1", dawson(0.1), 0.09933599239785286650790, kRel);
    expect_near("dawson 1", dawson(1.0), 0.5380795069127684191364, kRel);
    expect_near("dawson 2.5", dawson(2.5), 0.2230837221674354811269, kRel);
    expect_near("dawson -1.7", dawson(-1.7), -0.3725593489740788997730, kRel);
    expect_near("dawson 10", dawson(10.0), 0.05025384718759852803275, kRel);
    expect_near("dawson 30", dawson(30.0), 0.01667594140105917579844, 1e-11);

    expect_near("fresnel_s 0.5", fresnel_s(0.5), 0.06473243285999927761148, kRel);
    expect_near("fresnel_c 0.5", fresnel_c(0.5), 0.4923442258714463928788, kRel);
    expect_near("fresnel_s 1", fresnel_s(1.0), 0.4382591473903547660768, kRel);
    expect_near("fresnel_c 1", fresnel_c(1.0), 0.7798934003768228294742, kRel);
    expect_near("fresnel_s 2", fresnel_s(2.0), 0.3434156783636982421953, kRel);
    expect_near("fresnel_c 2", fresnel_c(2.0), 0.4882534060753407545002, kRel);
    expect_near("fresnel_s 3", fresnel_s(3.0), 0.4963129989673750360976, kRel);
    expect_near("fresnel_c 3", fresnel_c(3.0), 0.6057207892976856295562, kRel);
    expect_near("fresnel_s -1.5", fresnel_s(-1.5), -0.6975049600820930130807, kRel);
    expect_near("fresnel_c -1.5", fresnel_c(-1.5), -0.4452611760398215350646, kRel);

    expect_near("e1 0.01", expint_e1(0.01), 4.037929576538113811177, kRel);
    expect_near("e1 0.5", expint_e1(0.5), 0.5597735947761608117468, kRel);
    expect_near("e1 1", expint_e1(1.0), 0.2193839343955202736772, kRel);
    expect_near("e1 3", expint_e1(3.0), 0.01304838109419703741250, kRel);
    expect_near("e1 10", expint_e1(10.0), 0.000004156968929685324277403, kRel);
    expect_near("e1 40", expint_e1(40.0), 1.036773261451656972151e-19, kRel);
    expect_near("ei -5", expint_ei(-5.0), -0.001148295591275325797331, kRel);
    expect_near("ei -0.3", expint_ei(-0.3), -0.9056766516758467398461, kRel);
    expect_near("ei 0.5", expint_ei(0.5), 0.4542199048631735799205, kRel);
    expect_near("ei 2", expint_ei(2.0), 4.954234356001890163380, kRel);
    expect_near("ei 10", expint_ei(10.0), 2492.228976241877759138, kRel);
    expect_near("en 1 0.5", expint_en(1, 0.5), 0.5597735947761608117468, kRel);
    expect_near("en 2 0.5", expint_en(2, 0.5), 0.3266438623245530177304, kRel);
    expect_near("en 3 2", expint_en(3, 2.0), 0.03013337979781589318748, kRel);
    expect_near("en 5 0.1", expint_en(5, 0.1), 0.2190159522402804608851, kRel);
    expect_near("en 4 10", expint_en(4, 10.0), 0.000003304101410547010645260, kRel);
    expect_near("en 0 2", expint_en(0, 2.0), 0.06766764161830634594700, kRel);

    expect_near("si 0.5", si(0.5), 0.4931074180430666891616, kRel);
    expect_near("ci 0.5", ci(0.5), -0.1777840788066129013358, kRel);
    expect_near("shi 0.5", shi(0.5), 0.5069967498196671958337, kRel);
    expect_near("chi 0.5", chi(0.5), -0.05277684495649361591314, kRel);
    expect_near("si 2", si(2.0), 1.605412976802694848577, kRel);
    expect_near("ci 2", ci(2.0), 0.4229808287748649956986, kRel);
    expect_near("shi 2", shi(2.0), 2.501567433354975641473, kRel);
    expect_near("chi 2", chi(2.0), 2.452666922646914521906, kRel);
    expect_near("si 7", si(7.0), 1.454596614248093590615, kRel);
    expect_near("ci 7", ci(7.0), 0.07669527848218451838292, kRel);
    expect_near("shi 7", shi(7.0), 95.75242940861650314564, kRel);
    expect_near("chi 7", chi(7.0), 95.75231392688489280742, kRel);
    expect_near("si 15", si(15.0), 1.618194443708368739124, kRel);
    expect_near("ci 15", ci(15.0), 0.04627867767436043960431, kRel);
    expect_near("shi 15", shi(15.0), 117477.9262453937449286, kRel);
    expect_near("chi 15", chi(15.0), 117477.9262453745586497, kRel);
}

void test_reference_special() {
    expect_near("zeta 2", riemann_zeta(2.0), 1.644934066848226436472, kRel);
    expect_near("zeta 3", riemann_zeta(3.0), 1.202056903159594285400, kRel);
    expect_near("zeta 1.5", riemann_zeta(1.5), 2.612375348685488343349, kRel);
    expect_near("zeta 4.25", riemann_zeta(4.25), 1.066954190711214532450, kRel);
    expect_near("zeta 10", riemann_zeta(10.0), 1.000994575127818085337, kRel);

    expect_near("hyp1f1 1 2 0.5", hyp1f1(1.0, 2.0, 0.5), 1.297442541400256293697, kRel);
    expect_near("hyp1f1 0.5 1.5 -2", hyp1f1(0.5, 1.5, -2.0), 0.5981440066613041014657, kRel);
    expect_near("hyp1f1 2 3 4", hyp1f1(2.0, 3.0, 4.0), 20.59930626242908965429, kRel);
    expect_near("hyp2f1 1 1 2 0.5", hyp2f1(1.0, 1.0, 2.0, 0.5), 1.386294361119890618834, kRel);
    expect_near("hyp2f1 0.5 1 1.5 -0.3", hyp2f1(0.5, 1.0, 1.5, -0.3), 0.9148664892455718901695,
                kRel);
    expect_near("hyp2f1 2 3 4 0.9", hyp2f1(2.0, 3.0, 4.0, 0.9), 21.78942310292967094086, kRel);

    expect_near("ellint_k 0.5", ellint_k(0.5), 1.854074677301371918434, kRel);
    expect_near("ellint_e 0.5", ellint_e(0.5), 1.350643881047675502520, kRel);
    expect_near("ellint_k 0.9", ellint_k(0.9), 2.578092113348173292683, kRel);
    expect_near("ellint_e 0.9", ellint_e(0.9), 1.104774732704073307916, kRel);
    expect_near("ellint_k 0.999", ellint_k(0.999), 4.841132560550296586992, kRel);
    expect_near("ellint_e 0.999", ellint_e(0.999), 1.002170790834445167577, kRel);

    expect_near("ai -5", airy_ai(-5.0), 0.3507610090241143197880, 1e-9);
    expect_near("bi -5", airy_bi(-5.0), -0.1383691349016005768500, 1e-9);
    expect_near("ai -1", airy_ai(-1.0), 0.5355608832923521187995, kRel);
    expect_near("bi -1", airy_bi(-1.0), 0.1039973894969446118887, kRel);
    expect_near("ai 0.5", airy_ai(0.5), 0.2316936064808334897691, kRel);
    expect_near("bi 0.5", airy_bi(0.5), 0.8542770431031554933000, kRel);
    expect_near("ai 2", airy_ai(2.0), 0.03492413042327437913532, 1e-10);
    expect_near("bi 2", airy_bi(2.0), 3.298094999978214710281, kRel);
    expect_near("ai 4", airy_ai(4.0), 0.0009515638512048018736215, 1e-9);
    expect_near("bi 4", airy_bi(4.0), 83.84707140846813992258, 1e-9);

    expect_near("besselj 0 1", bessel_j(0, 1.0), 0.7651976865579665514497, kRel);
    expect_near("besselj 1 2.5", bessel_j(1, 2.5), 0.4970941024642740380108, kRel);
    expect_near("besselj 3 10", bessel_j(3, 10.0), 0.05837937930518681234294, kRel);
    expect_near("besselj 2 0.5", bessel_j(2, 0.5), 0.03060402345868264130741, kRel);
    expect_near("besselj 5 15", bessel_j(5, 15.0), 0.1304561345650295526659, 1e-11);
    expect_near("besseli 0 1", bessel_i(0, 1.0), 1.266065877752008335598, kRel);
    expect_near("besseli 1 2.5", bessel_i(1, 2.5), 2.516716245288698441528, kRel);
    expect_near("besseli 3 10", bessel_i(3, 10.0), 1758.380716610853238100, kRel);
    expect_near("sphj 0 1", spherical_bessel_j(0, 1.0), 0.8414709848078965066525, kRel);
    expect_near("sphj 1 2", spherical_bessel_j(1, 2.0), 0.4353977749799916173478, kRel);
    expect_near("sphj 3 5", spherical_bessel_j(3, 5.0), 0.2298206181642960104383, kRel);
}

// ---------------------------------------------------------------------------
// Layer 2: closed forms and identities.
// ---------------------------------------------------------------------------

void test_identities() {
    // Digamma: psi(x + 1) = psi(x) + 1/x, and psi(1/2) = -gamma - 2 ln 2.
    for (double x : {0.3, 1.7, 4.2, -0.7}) {
        expect_near("digamma recurrence", digamma(x + 1.0), *digamma(x) + 1.0 / x, 1e-13);
    }
    expect_near("digamma 1/2 closed", digamma(0.5),
                -0.57721566490153286061 - 2.0 * std::log(2.0), kRel);

    // Regularized incomplete gamma: P + Q = 1, and P(1, x) = 1 - exp(-x).
    for (double a : {0.3, 2.0, 7.5}) {
        for (double x : {0.2, 1.0, 9.0}) {
            expect_near("P+Q", numina::special::Result<double>(*gamma_p(a, x) + *gamma_q(a, x)),
                        1.0, 1e-13);
        }
    }
    expect_near("P(1,x)", gamma_p(1.0, 2.5), 1.0 - std::exp(-2.5), kRel);

    // Beta: B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b) and B(1, 1) = 1.
    expect_near("beta 1 1", beta(1.0, 1.0), 1.0, kRel);
    expect_near("beta 4 2 closed", beta(4.0, 2.0), 1.0 / 20.0, kRel);

    // Dawson: odd, and F(x) ~ x for small x.
    expect_near("dawson odd", dawson(-2.2), -*dawson(2.2), kRel);
    expect_near("dawson small", dawson(1e-8), 1e-8, kRel);

    // Fresnel at zero and their oddness.
    expect_near("fresnel_s 0", fresnel_s(0.0), 0.0, kRel);
    expect_near("fresnel_c 0", fresnel_c(0.0), 0.0, kRel);
    expect_near("fresnel_c odd", fresnel_c(-1.2), -*fresnel_c(1.2), kRel);
    expect_near("fresnel_s odd", fresnel_s(-1.2), -*fresnel_s(1.2), kRel);

    // Recurrence of E_n: n E_{n+1}(x) = exp(-x) - x E_n(x), crossing the x = 1 branch point.
    for (int n = 1; n <= 4; ++n) {
        for (double x : {0.4, 1.0, 2.7}) {
            const double lhs = n * *expint_en(n + 1, x);
            const double rhs = std::exp(-x) - x * *expint_en(n, x);
            expect_near("E_n recurrence", numina::special::Result<double>(lhs), rhs, 1e-12);
        }
    }
    // E_n(0) = 1/(n-1) for n >= 2.
    expect_near("E_3(0)", expint_en(3, 0.0), 0.5, kRel);
    // Ei(x) = -E_1(-x) for x < 0 by definition, and E_1(x) = -Ei(-x) for x > 0.
    expect_near("E1 = -Ei(-x)", expint_e1(2.0), -*expint_ei(-2.0), kRel);

    // Si(0) = 0, Shi is odd, and Ci(x) ~ gamma + ln x for small x.
    expect_near("si 0", si(0.0), 0.0, kRel);
    expect_near("shi odd", shi(-0.9), -*shi(0.9), kRel);
    expect_near("ci small", ci(1e-6), 0.57721566490153286061 + std::log(1e-6), 1e-9);

    // Zeta: zeta(2) = pi^2 / 6; zeta(4) = pi^4 / 90.
    expect_near("zeta 2 closed", riemann_zeta(2.0),
                std::numbers::pi * std::numbers::pi / 6.0, kRel);
    expect_near("zeta 4 closed", riemann_zeta(4.0),
                std::pow(std::numbers::pi, 4.0) / 90.0, kRel);
    // Polylog: Li_1(z) = -ln(1 - z), Li_2(1/2) = pi^2/12 - ln^2(2)/2.
    expect_near("polylog 1", polylog(1.0, 0.4), -std::log(1.0 - 0.4), kRel);
    expect_near("polylog 2 half", polylog(2.0, 0.5),
                std::numbers::pi * std::numbers::pi / 12.0 - 0.5 * std::log(2.0) * std::log(2.0),
                kRel);

    // 1F1(a; a; z) = exp(z); 2F1(1, 1; 2; z) = -ln(1 - z)/z.
    expect_near("1F1 a=b", hyp1f1(1.3, 1.3, 0.8), std::exp(0.8), kRel);
    expect_near("2F1 log", hyp2f1(1.0, 1.0, 2.0, 0.6), -std::log(1.0 - 0.6) / 0.6, kRel);

    // Orthogonal polynomials against closed forms.
    const double x = 0.37;
    expect_near("P2", legendre(2, x), 0.5 * (3.0 * x * x - 1.0), kRel);
    expect_near("P3", legendre(3, x), 0.5 * (5.0 * x * x * x - 3.0 * x), kRel);
    expect_near("T3", chebyshev_t(3, x), 4.0 * x * x * x - 3.0 * x, kRel);
    expect_near("T5 = cos(5 acos x)", chebyshev_t(5, x), std::cos(5.0 * std::acos(x)), 1e-13);
    expect_near("U2", chebyshev_u(2, x), 4.0 * x * x - 1.0, kRel);
    expect_near("U4 = sin(5t)/sin(t)", chebyshev_u(4, x),
                std::sin(5.0 * std::acos(x)) / std::sin(std::acos(x)), 1e-12);
    expect_near("H2", hermite_h(2, x), 4.0 * x * x - 2.0, kRel);
    expect_near("H3", hermite_h(3, x), 8.0 * x * x * x - 12.0 * x, kRel);
    expect_near("L1^a", laguerre(1, 0.5, x), 1.5 - x, kRel);
    expect_near("L2^0", laguerre(2, 0.0, x), 1.0 - 2.0 * x + 0.5 * x * x, kRel);
    // Jacobi with alpha = beta = 0 is the Legendre polynomial.
    for (int n = 0; n <= 6; ++n) {
        expect_near("Jacobi = Legendre", jacobi(n, 0.0, 0.0, x), *legendre(n, x), 1e-13);
    }
    // P_1^(alpha, beta)(x) = (alpha + 1) + (alpha + beta + 2)(x - 1)/2; here alpha = 1, beta = 0.
    expect_near("P_1^(1,0)", jacobi(1, 1.0, 0.0, x), 2.0 + 1.5 * (x - 1.0), kRel);

    // Elliptic: K(0) = E(0) = pi/2, E(1) = 1 and the Legendre relation at m = 1/2.
    expect_near("K(0)", ellint_k(0.0), std::numbers::pi / 2.0, kRel);
    expect_near("E(0)", ellint_e(0.0), std::numbers::pi / 2.0, kRel);
    expect_near("E(1)", ellint_e(1.0), 1.0, kRel);
    // Legendre relation at k = 1/sqrt(2): 2 E K - K^2 = pi/2.
    {
        const double k = *ellint_k(0.5);
        const double e = *ellint_e(0.5);
        expect_near("Legendre relation", numina::special::Result<double>(2.0 * e * k - k * k),
                    std::numbers::pi / 2.0, 1e-13);
    }

    // Airy at zero: Ai(0) = c1 and Bi(0) = sqrt(3) c1, with c1 = 0.3550280538878172.
    expect_near("Ai(0)", airy_ai(0.0), 0.35502805388781723926, kRel);
    expect_near("Bi(0)", airy_bi(0.0), std::sqrt(3.0) * 0.35502805388781723926, kRel);

    // Bessel: J_0 and J_1 closed relations, I_0 and I_1 at zero.
    expect_near("J0(0)", bessel_j(0, 0.0), 1.0, kRel);
    expect_near("J2(0)", bessel_j(2, 0.0), 0.0, kRel);
    expect_near("I0(0)", bessel_i(0, 0.0), 1.0, kRel);
    // Parity: J_n(-x) = (-1)^n J_n(x) and I_n(-x) = (-1)^n I_n(x), for n odd and negative x.
    expect_near("J1 odd", bessel_j(1, -2.5), -0.4970941024642740380108, kRel);
    expect_near("I1 odd", bessel_i(1, -2.5), -2.516716245288698441528, kRel);
    expect_near("J1 recurrence", bessel_j(2, 3.0),
                2.0 / 3.0 * *bessel_j(1, 3.0) - *bessel_j(0, 3.0), 1e-12);
    // j_0(x) = sin(x)/x; j_1(x) = sin(x)/x^2 - cos(x)/x.
    expect_near("j0 closed", spherical_bessel_j(0, 2.5), std::sin(2.5) / 2.5, kRel);
    expect_near("j1 closed", spherical_bessel_j(1, 2.5),
                std::sin(2.5) / (2.5 * 2.5) - std::cos(2.5) / 2.5, kRel);
    expect_near("j_n(0), n>=1", spherical_bessel_j(2, 0.0), 0.0, kRel);
}

// ---------------------------------------------------------------------------
// Layer 3: domains. Each documented limit yields an error, not a silent value.
// ---------------------------------------------------------------------------

void test_domains() {
    using E = SpecialError;
    expect_error("digamma(0)", digamma(0.0), E::domain);
    expect_error("digamma(-3)", digamma(-3.0), E::domain);
    expect_error("gamma_p(-1, 1)", gamma_p(-1.0, 1.0), E::domain);
    expect_error("gamma_q(1, -1)", gamma_q(1.0, -1.0), E::domain);
    expect_error("beta(0, 1)", beta(0.0, 1.0), E::domain);
    // B(a, 1) = 1/a, which exceeds the double range for a = 1e-310 (subnormal).
    expect_error("beta overflow", beta(1e-310, 1.0), E::overflow);
    expect_error("fresnel_s(4)", fresnel_s(4.0), E::domain);
    expect_error("fresnel_c(-3.5)", fresnel_c(-3.5), E::domain);
    expect_error("expint_e1(0)", expint_e1(0.0), E::domain);
    expect_error("expint_e1(-1)", expint_e1(-1.0), E::domain);
    expect_error("expint_en(-1, 1)", expint_en(-1, 1.0), E::domain);
    expect_error("expint_en(1, 0)", expint_en(1, 0.0), E::domain);
    expect_error("expint_ei(0)", expint_ei(0.0), E::domain);
    expect_error("si(25)", si(25.0), E::domain);
    expect_error("ci(0)", ci(0.0), E::domain);
    expect_error("ci(-1)", ci(-1.0), E::domain);
    expect_error("chi(0)", chi(0.0), E::domain);
    expect_error("riemann_zeta(1)", riemann_zeta(1.0), E::domain);
    expect_error("riemann_zeta(0.5)", riemann_zeta(0.5), E::domain);
    expect_error("polylog(2, 1)", polylog(2.0, 1.0), E::domain);
    expect_error("hyp1f1 b=0", hyp1f1(1.0, 0.0, 1.0), E::domain);
    expect_error("hyp2f1 |z|>=1", hyp2f1(1.0, 1.0, 2.0, 1.0), E::domain);
    expect_error("airy_ai(6)", airy_ai(6.0), E::domain);
    expect_error("airy_bi(-6)", airy_bi(-6.0), E::domain);
    expect_error("ellint_k(1)", ellint_k(1.0), E::domain);
    expect_error("ellint_e(1.5)", ellint_e(1.5), E::domain);
    expect_error("bessel_j n<0", bessel_j(-1, 1.0), E::domain);
    expect_error("bessel_j |x|>20", bessel_j(0, 25.0), E::domain);
    expect_error("spherical_bessel_j n<0", spherical_bessel_j(-2, 1.0), E::domain);
    expect_error("legendre n<0", legendre(-1, 0.5), E::domain);
    expect_error("chebyshev_t n<0", chebyshev_t(-1, 0.5), E::domain);
    expect_error("hermite_h n<0", hermite_h(-1, 0.5), E::domain);
    expect_error("laguerre n<0", laguerre(-1, 0.0, 0.5), E::domain);
    expect_error("jacobi alpha<=-1", jacobi(2, -1.0, 0.0, 0.5), E::domain);
    expect_error("dawson inf", dawson(std::numeric_limits<double>::infinity()), E::domain);
}

} // namespace

/**
 * @brief Runs every test layer and reports the number of passed checks.
 * @return 0 when all checks pass, 1 otherwise.
 */
int main() {
    test_reference_gamma_family();
    test_reference_integrals();
    test_reference_special();
    test_identities();
    test_domains();

    std::printf("numina_special: %d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
