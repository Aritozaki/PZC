// 2PCF xi(r) in a periodic cubic box with the Landy-Szalay estimator.
// DD and DR are counted by brute force; RR is the exact (analytic) RR of a periodic box.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.hpp"
#include "pairs.hpp"

namespace {

using zeta::cli::read_catalogue;
using zeta::cli::to_bool;
using zeta::cli::to_count;
using zeta::cli::to_number;

const double kPi = std::acos(-1.0);

struct Options {
    std::string data, randoms, output = "xi.txt";
    double box = 0, rmin = 0, rmax = 0;
    int nr = 0;
    uint64_t batch = uint64_t(1) << 30;
};

const char* kUsage =
    "usage: pzc2 parameter.ini\n"
    "       pzc2 parameter.ini --rmax 120      (command-line options override the file)\n"
    "\n"
    "Landy-Szalay 2PCF xi(r) of a periodic box: DD and DR are counted, RR is analytic.\n"
    "Parameters (the same names are accepted in the file and as --name VALUE):\n"
    "  data        catalogue of data points: text, one point per line, x y z first\n"
    "  randoms     catalogue of random points, same format\n"
    "  output      output file (default xi.txt)\n"
    "  box         side length of the periodic box\n"
    "  rmin, rmax  range of the separation r; rmax <= box/2\n"
    "  nr          number of linear radial bins\n"
    "  batch       approximate distance tests per kernel launch (default 2^30)\n"
    "See parameter_2pcf.ini in the repository for a commented example.\n";

void set_option(Options& o, const std::string& key, const std::string& value) {
    if (key == "data") o.data = value;
    else if (key == "randoms") o.randoms = value;
    else if (key == "output" || key == "out") o.output = value;
    else if (key == "box") o.box = to_number(key, value);
    else if (key == "rmin") o.rmin = to_number(key, value);
    else if (key == "rmax") o.rmax = to_number(key, value);
    else if (key == "nr") o.nr = to_count(key, value, 100000);
    else if (key == "batch") {
        const double v = to_number(key, value);
        if (v < 1 || v > 1e15) throw std::runtime_error("'batch' out of range");
        o.batch = static_cast<uint64_t>(v);
    } else {
        throw std::runtime_error("unknown parameter '" + key + "'");
    }
}

Options parse(int argc, char** argv) {
    Options o;
    zeta::cli::parse_arguments(argc, argv, kUsage, {}, [&](const std::string& key, const std::string& value) {
        set_option(o, key, value);
    });
    if (o.data.empty() || o.randoms.empty()) throw std::runtime_error("'data' and 'randoms' are required");
    if (!(o.box > 0)) throw std::runtime_error("'box' must be positive");
    if (!(o.rmin >= 0 && o.rmax > o.rmin)) throw std::runtime_error("need 0 <= rmin < rmax");
    // Beyond L/2 the sphere of radius r leaves the minimum-image cube and the exact RR is wrong.
    if (o.rmax > o.box / 2) throw std::runtime_error("rmax must not exceed box/2");
    if (o.nr < 1) throw std::runtime_error("'nr' is required");
    return o;
}

zeta::Binning make_binning(const Options& o) {
    zeta::Binning b{};
    b.box = o.box;
    b.rmin = o.rmin;
    b.rmax = o.rmax;
    b.nr = o.nr;
    b.inv_dr = o.nr / (o.rmax - o.rmin);
    return b;
}

// Probability that a pair of uniform random points has its minimum-image distance in bin i:
// the shell volume over the box volume. Exact for r <= box/2.
double shell_fraction(const zeta::Binning& b, int i) {
    const double dr = (b.rmax - b.rmin) / b.nr;
    const double lo = b.rmin + i * dr, hi = b.rmin + (i + 1) * dr;
    return 4.0 * kPi / 3.0 * (hi - lo) * (hi * hi + hi * lo + lo * lo) / (b.box * b.box * b.box);
}

void write_results(const Options& o, const zeta::Binning& b, size_t nd, size_t nr,
                   const zeta::PairCounts& c) {
    FILE* out = std::fopen(o.output.c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + o.output);

    const double D = static_cast<double>(nd), R = static_cast<double>(nr);
    const double pairs_dd = D * (D - 1) / 2, pairs_dr = D * R, pairs_rr = R * (R - 1) / 2;
    const double dr_w = (b.rmax - b.rmin) / b.nr;

    std::fprintf(out, "# N_data=%zu N_random=%zu box=%.10g\n", nd, nr, o.box);
    std::fprintf(out, "# Landy-Szalay: xi = (dd - 2 dr + rr) / rr with dd = DD/pairs_DD, dr = DR/pairs_DR, rr = RR/pairs_RR,\n");
    std::fprintf(out, "# pairs_DD = N_D(N_D-1)/2, pairs_DR = N_D N_R, pairs_RR = N_R(N_R-1)/2.\n");
    std::fprintf(out, "# DD counts each pair once and DR every data-random pair; both are counted. RR is the exact\n");
    std::fprintf(out, "# expectation for N_R random points in a periodic box: pairs_RR times shell volume / box volume.\n");
    std::fprintf(out, "# %10s  %10s  %14s  %14s  %20s  %16s\n", "r_lo", "r_hi", "DD", "DR", "RR", "xi");
    for (int i = 0; i < b.nr; ++i) {
        const double rr_exact = shell_fraction(b, i) * pairs_rr;
        const double dd = c.dd[i] / pairs_dd, dr = c.dr[i] / pairs_dr, rr = rr_exact / pairs_rr;
        const double xi = (dd - 2 * dr + rr) / rr;
        std::fprintf(out, "  %10.4f  %10.4f  %14llu  %14llu  %20.12e  %16.12f\n",
                     b.rmin + i * dr_w, b.rmin + (i + 1) * dr_w,
                     static_cast<unsigned long long>(c.dd[i]), static_cast<unsigned long long>(c.dr[i]),
                     rr_exact, xi);
    }
    if (std::fclose(out) != 0) throw std::runtime_error("error writing " + o.output);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const zeta::Binning binning = make_binning(o);
        const std::vector<zeta::Vec3> data = read_catalogue(o.data);
        const std::vector<zeta::Vec3> randoms = read_catalogue(o.randoms);
        zeta::cli::warn_if_not_filling_box("data", data, o.box);
        zeta::cli::warn_if_not_filling_box("random", randoms, o.box);
        if (data.size() < 2) throw std::runtime_error("need at least 2 data points");
        if (randoms.size() < 2) throw std::runtime_error("need at least 2 random points");
        std::fprintf(stderr, "data: %zu   randoms: %zu   bins: %d\n", data.size(),
                     randoms.size(), binning.nr);

        const zeta::PairCounts counts = zeta::count_pairs(binning, data, randoms, o.batch);
        write_results(o, binning, data.size(), randoms.size(), counts);
        std::fprintf(stderr, "wrote %s\n", o.output.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n(pzc2 --help lists the parameters)\n", e.what());
        return 1;
    }
}
