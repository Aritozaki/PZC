// Connected 3PCF zeta(r1, r2, phi) in a periodic cubic box.
// DDD and DDR are counted by brute force; DRR and RRR are analytic.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "count.hpp"

namespace {

const double kPi = std::acos(-1.0);

struct Options {
    std::string data, randoms, out = "zeta.txt";
    double box = 0, rmin = 0, rmax = 0;
    int nr = 0, nphi = 0;
    bool isosceles = false;
    uint64_t batch = uint64_t(1) << 30;
};

const char* kUsage =
    "usage: zeta3pcf --data FILE --randoms FILE --box L --rmin R --rmax R\n"
    "                --nr N --nphi N [--isosceles] [--out FILE] [--batch N]\n"
    "  catalogues: text, one point per line, first three columns x y z\n"
    "  --isosceles  only triangles with r1 and r2 in the same radial bin\n"
    "  --batch      triplets per kernel launch (default 2^30)\n";

double to_number(const std::string& flag, const char* text) {
    char* end = nullptr;
    const double v = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(v)) {
        throw std::runtime_error("bad value for " + flag + ": " + text);
    }
    return v;
}

int to_count(const std::string& flag, const char* text) {
    const double v = to_number(flag, text);
    if (v < 1 || v > 1e6 || v != std::floor(v)) {
        throw std::runtime_error(flag + " must be a positive integer");
    }
    return static_cast<int>(v);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int a = 1; a < argc; ++a) {
        const std::string f = argv[a];
        if (f == "--isosceles") { o.isosceles = true; continue; }
        if (f == "--help" || f == "-h") { std::fputs(kUsage, stdout); std::exit(0); }
        if (a + 1 >= argc) throw std::runtime_error("missing value for " + f);
        const char* v = argv[++a];
        if (f == "--data") o.data = v;
        else if (f == "--randoms") o.randoms = v;
        else if (f == "--out") o.out = v;
        else if (f == "--box") o.box = to_number(f, v);
        else if (f == "--rmin") o.rmin = to_number(f, v);
        else if (f == "--rmax") o.rmax = to_number(f, v);
        else if (f == "--nr") o.nr = to_count(f, v);
        else if (f == "--nphi") o.nphi = to_count(f, v);
        else if (f == "--batch") {
            const double b = to_number(f, v);
            if (b < 1 || b > 1e15) throw std::runtime_error("--batch out of range");
            o.batch = static_cast<uint64_t>(b);
        } else {
            throw std::runtime_error("unknown option " + f);
        }
    }
    if (o.data.empty() || o.randoms.empty()) throw std::runtime_error("--data and --randoms are required");
    if (!(o.box > 0)) throw std::runtime_error("--box must be positive");
    if (!(o.rmin >= 0 && o.rmax > o.rmin)) throw std::runtime_error("need 0 <= rmin < rmax");
    // Beyond L/2 the periodic images overlap and the analytic volumes are wrong.
    if (o.rmax > o.box / 2) throw std::runtime_error("rmax must not exceed box/2");
    if (o.nr < 1 || o.nr > 1000) throw std::runtime_error("--nr must be in [1, 1000]");
    if (o.nphi < 1 || o.nphi > zeta::kMaxPhiBins) {
        throw std::runtime_error("--nphi must be in [1, " + std::to_string(zeta::kMaxPhiBins) + "]");
    }
    return o;
}

std::vector<zeta::Vec3> read_catalogue(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<zeta::Vec3> points;
    std::string line;
    for (size_t number = 1; std::getline(in, line); ++number) {
        std::replace(line.begin(), line.end(), ',', ' ');
        const size_t start = line.find_first_not_of(" \t\r");
        if (start == std::string::npos || line[start] == '#') continue;
        std::istringstream row(line);
        zeta::Vec3 p;
        if (!(row >> p.x >> p.y >> p.z) || !std::isfinite(p.x + p.y + p.z)) {
            throw std::runtime_error(path + ": bad line " + std::to_string(number));
        }
        points.push_back(p);
    }
    return points;
}

zeta::Binning make_binning(const Options& o) {
    zeta::Binning b{};
    b.box = o.box;
    b.rmin = o.rmin;
    b.rmax = o.rmax;
    b.nr = o.nr;
    b.nphi = o.nphi;
    b.inv_dr = o.nr / (o.rmax - o.rmin);
    b.isosceles = o.isosceles;
    for (int p = 0; p <= o.nphi; ++p) b.cos_edge[p] = std::cos(kPi * p / o.nphi);
    b.cos_edge[0] = 1.0;
    b.cos_edge[o.nphi] = -1.0;
    return b;
}

// Probability that one (vertex, unordered leg pair) of uniform random points
// lands in bin (b1, b2, p):
//   V1 V2 (cos phi_lo - cos phi_hi) / (2 V^2),  halved if b1 == b2
// because the two legs are then interchangeable.
double uniform_fraction(const zeta::Binning& b, int b1, int b2, int p) {
    const double dr = (b.rmax - b.rmin) / b.nr;
    auto shell = [&](int i) {
        const double lo = b.rmin + i * dr, hi = b.rmin + (i + 1) * dr;
        return 4.0 * kPi / 3.0 * (hi - lo) * (hi * hi + hi * lo + lo * lo);
    };
    const double volume = b.box * b.box * b.box;
    const double f = (shell(b1) / volume) * (shell(b2) / volume) *
                     (b.cos_edge[p] - b.cos_edge[p + 1]) / 2.0;
    return b1 == b2 ? f / 2.0 : f;
}

void write_results(const Options& o, const zeta::Binning& b, size_t nd, size_t nr,
                   const std::vector<uint64_t>& ddd, const std::vector<uint64_t>& ddr) {
    FILE* out = std::fopen(o.out.c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + o.out);

    const double D = static_cast<double>(nd), R = static_cast<double>(nr);
    const double norm_ddd = D * (D - 1) * (D - 2);
    const double norm_ddr = 3.0 * D * (D - 1) * R;
    const double norm_drr = 3.0 * D * R * (R - 1);
    const double norm_rrr = R * (R - 1) * (R - 2);
    const double dr = (b.rmax - b.rmin) / b.nr;

    std::fprintf(out, "# N_data=%zu N_random=%zu box=%.17g isosceles=%d\n", nd, nr, o.box, o.isosceles ? 1 : 0);
    std::fprintf(out, "# DDD, DDR counted; DRR, RRR analytic. DDR and DRR are summed over the 3 vertex types.\n");
    std::fprintf(out, "# r1_lo r1_hi r2_lo r2_hi phi_lo_deg phi_hi_deg DDD DDR DRR RRR zeta\n");

    for (int b1 = 0; b1 < b.nr; ++b1) {
        const int last = b.isosceles ? b1 : b.nr - 1;
        for (int b2 = b1; b2 <= last; ++b2) {
            for (int p = 0; p < b.nphi; ++p) {
                const size_t n = static_cast<size_t>(b.shape_index(b1, b2)) * b.nphi + p;
                const double f = uniform_fraction(b, b1, b2, p);
                const double ddd_hat = ddd[n] / norm_ddd;
                const double ddr_hat = ddr[n] / norm_ddr;
                const double drr_hat = f, rrr_hat = f;  // exact in a periodic box
                const double z = (ddd_hat - 3 * ddr_hat + 3 * drr_hat - rrr_hat) / rrr_hat;
                std::fprintf(out, "%.10g %.10g %.10g %.10g %.10g %.10g %llu %llu %.17g %.17g %.17g\n",
                             b.rmin + b1 * dr, b.rmin + (b1 + 1) * dr,
                             b.rmin + b2 * dr, b.rmin + (b2 + 1) * dr,
                             180.0 * p / b.nphi, 180.0 * (p + 1) / b.nphi,
                             static_cast<unsigned long long>(ddd[n]),
                             static_cast<unsigned long long>(ddr[n]),
                             f * norm_drr, f * norm_rrr, z);
            }
        }
    }
    if (std::fclose(out) != 0) throw std::runtime_error("error writing " + o.out);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const zeta::Binning binning = make_binning(o);
        const std::vector<zeta::Vec3> data = read_catalogue(o.data);
        const std::vector<zeta::Vec3> randoms = read_catalogue(o.randoms);
        if (data.size() < 3) throw std::runtime_error("need at least 3 data points");
        if (randoms.size() < 3) throw std::runtime_error("need at least 3 random points");
        std::fprintf(stderr, "data: %zu   randoms: %zu   bins: %d\n",
                     data.size(), randoms.size(), binning.nbins());

        const auto ddd = zeta::count_triplets(binning, data, nullptr, o.batch, "DDD");
        const auto ddr = zeta::count_triplets(binning, data, &randoms, o.batch, "DDR");
        write_results(o, binning, data.size(), randoms.size(), ddd, ddr);
        std::fprintf(stderr, "wrote %s\n", o.out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n%s", e.what(), kUsage);
        return 1;
    }
}
