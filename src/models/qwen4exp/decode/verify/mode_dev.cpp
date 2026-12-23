// DEVELOPMENT ONLY (branch modes, never committed): the quality modes' rules from $MODES_KNOBS, read again when the file changes.
//   force=M            every row in mode M
//   m1=rank,weight,sum,boost,keep,renorm    (m2 the same)
#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/log.hpp"
#include "expert_plan.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
namespace basalt::core {
void Verifier::mode_dev(bool& any) {
    static const char* const path = std::getenv("MODES_KNOBS");
    static long long seen = -1;
    if (path != nullptr && dm_ != nullptr && dm_->mode_rules != nullptr) {
        struct stat st{};
        const long long now = stat(path, &st) == 0 ? (long long) st.st_ino * 1000003ll + st.st_mtim.tv_nsec + st.st_mtim.tv_sec * 1000000000ll : 0;
        if (now != seen) {
            seen = now;
            cudaStreamSynchronize(cs_);
            unsigned long long c[8] = {};
            cudaMemcpy(c, dm_->mode_counts, sizeof c, cudaMemcpyDeviceToHost);
            if (c[0] > 0)
                basalt::log::info("basalt verify", "MODE COUNTS rows %llu missed/row %.3f out/row %.3f weight/row %.5f boosted/row %.3f rows with a miss %.4f",
                                  c[5], (double) c[1] / c[5], (double) c[2] / c[5], c[3] * 1e-6 / c[5], (double) c[4] / c[5], (double) c[6] / c[5]);
            cudaMemset(dm_->mode_counts, 0, 64);
            basalt::kernels::RouteRule r[basalt::kernels::kRouteModes];
            std::memcpy(r, basalt::kernels::kRouteRules, sizeof r);
            mode_force_ = 0;
            mode_refuse_ = false;
            char line[256] = "";
            if (FILE* f = std::fopen(path, "r")) {
                while (std::fgets(line, sizeof line, f)) {
                    int m = 0;
                    if (std::sscanf(line, "refuse=%d", &m) == 1) mode_refuse_ = m != 0;
                    if (std::sscanf(line, "force=%d", &m) == 1) mode_force_ = m;
                    basalt::kernels::RouteRule q;
                    if (std::sscanf(line, "m%d=%d,%f,%f,%f,%d,%d", &m, &q.rank, &q.weight, &q.sum, &q.boost, &q.keep, &q.renorm) == 7 && m >= 1 && m <= basalt::kernels::kRouteModes) r[m - 1] = q;
                }
                std::fclose(f);
            }
            cudaMemcpy(dm_->mode_rules, r, sizeof r, cudaMemcpyHostToDevice);
            basalt::log::info("basalt verify", "MODE KNOBS force %d m1 %d,%g,%g,%g,%d,%d", mode_force_, r[0].rank, r[0].weight, r[0].sum, r[0].boost, r[0].keep, r[0].renorm);
        }
    }
    if (mode_force_) any = true;
}
}  // namespace basalt::core
