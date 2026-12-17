// Copyright © 2026 Eigen Labs.
//
// Fused Lightning MTP input fusion (`Qwen4ExpMTPModule.fuseInputs`) for 1...8
// token windows (chained draft steps, prefold verify windows, short catches).
//
// Unfused `fuseInputs` dispatches 5 kernels per step:
//   1. `preFcNormEmbedding(tokenEmbeddings)` (`[1, T, 2048]` RMSNorm)
//   2. `fcEmbedding(...)` (`[1, T, 2048] -> [1, T, 2048]` 8-bit g64 QMV)
//   3. `preFcNormHidden(hidden)` (`[1, T, 8192]` WideRMSNorm)
//   4. `fcHidden(streams)` (`[1, T, 4, 2048] -> [1, T, 4, 2048]` 8-bit g64 QMV)
//   5. `(projectedEmbedding.expandedDimensions(axis: -2) + projectedHidden)`
//
// This module fuses them into 2 launches with exact 1-row QMV arithmetic:
//   - Launch A (`qwen4_mtp_fuse_norms`): concurrent 8,192-wide hidden RMSNorm
//     and 2,048-wide embedding RMSNorm in a single dispatch;
//   - Launch B (`qwen4_mtp_fuse_fc`): dual-bank 8-bit g64 QMV (`R = 2` output
//     rows per SIMD group) that loads `fc_hidden` weights ONCE per output row
//     across all `4 * T` streams, computes `pe` (`fc_embedding`) in the same
//     SIMD pass, and writes `pe + ph[s]` directly to `[B, T, 8192]`.
//
// Verified bit-for-bit at assistant load (`preCheck`) against the canonical
// 1-row `fuseInputs` on real MTP weights (`T = 1` stock `fuseInputs`, plus
// `T = 1...4` exact QMV); any mismatch keeps the stock 5-launch expression.
// Kill switch: `DARKBLOOM_QWEN4_MTP_FUSE_INPUTS=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMTPFuseInputs {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_FUSE_INPUTS"
    static let maxTokens = 8
    static let rowsPerSimdgroup = 2

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct NormKey: Hashable {
        let dtype: DType
        let weightDType: DType
        let batch: Int
        let tokens: Int
    }

    private struct FCKey: Hashable {
        let dtype: DType
        let bucket: Int
        let batch: Int
        let tokens: Int
    }

    private struct Selection {
        let single: Bool
        let multi: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedModules: [ObjectIdentifier: Selection] = [:]
    nonisolated(unsafe) private static var normLaunches: [NormKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var fcLaunches: [FCKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var countScalars: [Int: MLXArray] = [:]

    private static func cachedCount(_ count: Int) -> MLXArray {
        lock.withLock {
            if let hit = countScalars[count] { return hit }
            let arr = MLXArray([Int32(count)])
            eval(arr)
            if countScalars.count < 32 { countScalars[count] = arr }
            return arr
        }
    }

    private static func compatible(_ module: Qwen4ExpMTPModule) -> (
        fcE: QuantizedLinear, bE: MLXArray, fcH: QuantizedLinear, bH: MLXArray
    )? {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            module.hiddenSize == 2_048, module.hcCount == 4,
            module.preFcNormEmbedding.groupSize == nil,
            module.preFcNormEmbedding.dimensions == 2_048,
            module.preFcNormHidden.groupSize == nil,
            module.preFcNormHidden.dimensions == 8_192,
            module.preFcNormEmbedding.eps == module.preFcNormHidden.eps,
            module.preFcNormEmbedding.weight.shape == [2_048],
            module.preFcNormHidden.weight.shape == [8_192],
            module.preFcNormEmbedding.weight.dtype == module.preFcNormHidden.weight.dtype,
            [.bfloat16, .float32].contains(module.preFcNormEmbedding.weight.dtype),
            let fcE = module.fcEmbedding as? QuantizedLinear,
            let fcH = module.fcHidden as? QuantizedLinear,
            ObjectIdentifier(type(of: fcE)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: fcH)) == ObjectIdentifier(QuantizedLinear.self),
            fcE.bias == nil, fcH.bias == nil,
            fcE.mode == .affine, fcH.mode == .affine,
            fcE.bits == 8, fcH.bits == 8,
            fcE.groupSize == 64, fcH.groupSize == 64,
            let bE = fcE.biases, let bH = fcH.biases,
            fcE.weight.shape == [2_048, 512], fcH.weight.shape == [2_048, 512],
            fcE.scales.shape == [2_048, 32], fcH.scales.shape == [2_048, 32],
            bE.shape == [2_048, 32], bH.shape == [2_048, 32],
            fcE.weight.dtype == .uint32, fcH.weight.dtype == .uint32,
            fcE.scales.dtype == .bfloat16, fcH.scales.dtype == .bfloat16,
            bE.dtype == .bfloat16, bH.dtype == .bfloat16
        else { return nil }
        return (fcE, bE, fcH, bH)
    }

    static func apply(
        _ module: Qwen4ExpMTPModule, tokenEmbeddings: MLXArray, hidden: MLXArray
    ) -> MLXArray? {
        let id = ObjectIdentifier(module)
        guard tokenEmbeddings.ndim == 3, hidden.ndim == 3,
            tokenEmbeddings.dim(0) == hidden.dim(0),
            tokenEmbeddings.dim(1) == hidden.dim(1),
            tokenEmbeddings.dim(2) == 2_048, hidden.dim(2) == 8_192,
            tokenEmbeddings.dtype == .bfloat16, hidden.dtype == .bfloat16,
            let totalTokens = Optional(tokenEmbeddings.dim(0) * tokenEmbeddings.dim(1)),
            (1 ... maxTokens).contains(totalTokens),
            let sel = lock.withLock({ verifiedModules[id] }),
            totalTokens == 1 ? sel.single : sel.multi,
            let banks = compatible(module)
        else { return nil }
        return launchUnchecked(
            module, banks: banks, tokenEmbeddings: tokenEmbeddings, hidden: hidden)
    }

    private static func launchUnchecked(
        _ module: Qwen4ExpMTPModule,
        banks: (fcE: QuantizedLinear, bE: MLXArray, fcH: QuantizedLinear, bH: MLXArray),
        tokenEmbeddings: MLXArray, hidden: MLXArray
    ) -> MLXArray {
        let batch = tokenEmbeddings.dim(0)
        let tokens = tokenEmbeddings.dim(1)
        let total = batch * tokens
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)

        let nKey = NormKey(
            dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype,
            batch: batch, tokens: tokens)
        let nLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = normLaunches[nKey] { return hit }
            let built = normsKernel.prepare(
                template: [
                    ("T", DType.bfloat16),
                    ("WT", module.preFcNormEmbedding.weight.dtype),
                ],
                grid: (1_024, 1, total * 2),
                threadGroup: (1_024, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]],
                outputDTypes: [.bfloat16, .bfloat16])
            if normLaunches.count < 32 { normLaunches[nKey] = built }
            return built
        }
        let normed = nLaunch([
            tokenEmbeddings, hidden,
            module.preFcNormEmbedding.weight, module.preFcNormHidden.weight,
            eps, countArr,
        ])

        // For multi-token windows (`total >= 2`, i.e. `4 * total >= 8` stream rows),
        // MLX dispatches hardware matrix `affine_qmm_t` on `fcHidden`, which beats
        // scalar QMV while keeping the fused concurrent dual-RMSNorm launch above.
        if total > 1 {
            let pe = module.fcEmbedding(normed[0].reshaped(batch, tokens, 2_048))
            let ph = module.fcHidden(normed[1].reshaped(batch, tokens, 4, 2_048))
            return (pe.expandedDimensions(axis: -2) + ph).reshaped(batch, tokens, 8_192)
        }

        let fKey = FCKey(dtype: .bfloat16, bucket: 1, batch: batch, tokens: tokens)
        let fLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = fcLaunches[fKey] { return hit }
            let r = rowsPerSimdgroup
            let built = fcKernel.prepare(
                template: [
                    ("T", DType.bfloat16),
                    ("K_SIZE", 2_048),
                    ("N_SIZE", 2_048),
                    ("GS", 64),
                    ("ROWS", r),
                    ("MAX_T", 1),
                ],
                grid: (32, 2, 2_048 / (2 * r)),
                threadGroup: (32, 2, 1),
                outputShapes: [[batch, tokens, 8_192]],
                outputDTypes: [.bfloat16])
            if fcLaunches.count < 32 { fcLaunches[fKey] = built }
            return built
        }
        return fLaunch([
            normed[0], normed[1],
            banks.fcE.weight, banks.fcE.scales, banks.bE,
            banks.fcH.weight, banks.fcH.scales, banks.bH,
            countArr,
        ])[0]
    }

    @discardableResult
    static func preCheck(_ module: Qwen4ExpMTPModule) -> Bool {
        guard let banks = compatible(module) else { return false }
        let id = ObjectIdentifier(module)
        if lock.withLock({ verifiedModules[id] != nil }) { return true }
        var ok = true
        for (probe, (tokens, scale)) in [(1, Float(0.8)), (2, Float(2.5)), (4, Float(0.05))]
            .enumerated()
        where ok {
            let e = (MLXRandom.normal(
                [1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5030 + probe * 2))) * scale)
                .asType(.bfloat16)
            let h = (MLXRandom.normal(
                [1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5031 + probe * 2))) * scale)
                .asType(.bfloat16)
            let stock = (
                module.fcEmbedding(module.preFcNormEmbedding(e)).expandedDimensions(axis: -2)
                + module.fcHidden(module.preFcNormHidden(h).reshaped(1, tokens, 4, 2_048))
            ).reshaped(1, tokens, 8_192)
            let candidate = launchUnchecked(
                module, banks: banks, tokenEmbeddings: e, hidden: h)
            eval(stock, candidate)
            if !all(stock.view(dtype: .uint16) .== candidate.view(dtype: .uint16))
                .item(Bool.self)
            {
                ok = false
            }
        }
        var useSingle = false
        var useMulti = false
        if ok {
            func choose(tokens: Int, label: String) -> Bool {
                let es = (0 ..< 3).map { i in
                    MLXRandom.normal(
                        [1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5100 + tokens * 8 + i))
                    ).asType(.bfloat16)
                }
                let hs = (0 ..< 3).map { i in
                    MLXRandom.normal(
                        [1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5200 + tokens * 8 + i))
                    ).asType(.bfloat16)
                }
                eval(es + hs)
                return (try? Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1) { alt, i in
                    if alt {
                        return [
                            launchUnchecked(
                                module, banks: banks, tokenEmbeddings: es[i], hidden: hs[i])
                        ]
                    }
                    let stock = (
                        module.fcEmbedding(module.preFcNormEmbedding(es[i]))
                            .expandedDimensions(axis: -2)
                        + module.fcHidden(
                            module.preFcNormHidden(hs[i]).reshaped(1, tokens, 4, 2_048))
                    ).reshaped(1, tokens, 8_192)
                    return [stock]
                }) ?? false
            }
            useSingle = choose(tokens: 1, label: "mtp fuse inputs T=1")
            useMulti = choose(tokens: 4, label: "mtp fuse inputs T=4")
            lock.withLock {
                verifiedModules[id] = Selection(single: useSingle, multi: useMulti)
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-mtp-fuse-inputs] load-time self-check: \(ok ? "ok (single=\(useSingle), multi=\(useMulti))" : "mismatched (off)")\n"
                    .utf8))
        return ok
    }

    private static let normsKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_norms",
        inputNames: ["e", "h", "we", "wh", "eps", "count"],
        outputNames: ["ne", "nh"],
        source: """
            constexpr int N_READS = 4;
            threadgroup float partials[32];
            const uint lane = thread_index_in_simdgroup;
            const uint v = simdgroup_index_in_threadgroup;
            const uint z = threadgroup_position_in_grid.z;
            const uint total = uint(count[0]);
            const int t = int(v) * 32 + int(lane);

            if (z < total) {
              // 8,192-wide hidden RMSNorm (TG = 1024, NS = 32, BLOCKS = 2).
              constexpr int D = 8192;
              constexpr int TG = 1024;
              constexpr int NS = 32;
              constexpr int BLOCKS = 2;
              const device T* x_row = h + size_t(z) * D;
              device T* y_row = nh + size_t(z) * D;
              float vals[BLOCKS * N_READS];
              float tot = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = blk * TG * N_READS + t * N_READS + i;
                    const float xv = static_cast<float>(x_row[idx]);
                    vals[blk * N_READS + i] = xv;
                    tot = (xv * xv) + tot;
                  }
                }
                tot = 0.0f + tot;
              }
              const float part = simd_sum(tot);
              if (lane == 0) { partials[v] = part; }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              const float sum = simd_sum(partials[lane]);
              float inv;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + eps[0]);
              }
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = blk * TG * N_READS + t * N_READS + i;
                    const float sc = 1.0f + static_cast<float>(wh[idx]);
                    y_row[idx] = static_cast<T>((vals[blk * N_READS + i] * inv) * sc);
                  }
                }
              }
            } else {
              // 2,048-wide embedding RMSNorm (active TG = 512, NS = 16, BLOCKS = 1).
              constexpr int D = 2048;
              constexpr int NS = 16;
              const uint row = z - total;
              float vals[N_READS];
              float tot = 0.0f;
              if (v < uint(NS)) {
                const device T* x_row = e + size_t(row) * D;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = t * N_READS + i;
                    const float xv = static_cast<float>(x_row[idx]);
                    vals[i] = xv;
                    tot = (xv * xv) + tot;
                  }
                  tot = 0.0f + tot;
                }
                const float part = simd_sum(tot);
                if (lane == 0) { partials[v] = part; }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (v < uint(NS)) {
                device T* y_row = ne + size_t(row) * D;
                const float sum = simd_sum(int(lane) < NS ? partials[lane] : 0.0f);
                float inv;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + eps[0]);
                }
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = t * N_READS + i;
                    const float sc = 1.0f + static_cast<float>(we[idx]);
                    y_row[idx] = static_cast<T>((vals[i] * inv) * sc);
                  }
                }
              }
            }
            """,
        ensureRowContiguous: true)

    private static let fcKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_fc",
        inputNames: ["ne", "nh", "we", "se", "be", "wh", "sh", "bh", "tokens"],
        outputNames: ["y"],
        source: """
            constexpr int VPT = 8;
            constexpr int BLOCK = VPT * 32;
            constexpr int SCALE_STEP = GS / VPT;
            constexpr int R = ROWS;
            constexpr int BN = 2 * R;
            const uint n_tile = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int out_row = int(n_tile) * BN + int(sg) * R;
            if (out_row >= N_SIZE) { return; }

            const int count = min(MAX_T, int(tokens[0]));
            const int in_vec_size_w = K_SIZE;
            const int in_vec_size_g = K_SIZE / GS;

            const device uint8_t* wse = (const device uint8_t*)we
                + out_row * in_vec_size_w + int(lane) * VPT;
            auto sce = se + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
            auto bse = be + out_row * in_vec_size_g + int(lane) / SCALE_STEP;

            const device uint8_t* wsh = (const device uint8_t*)wh
                + out_row * in_vec_size_w + int(lane) * VPT;
            auto sch = sh + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
            auto bsh = bh + out_row * in_vec_size_g + int(lane) / SCALE_STEP;

            const device T* xpe = ne + int(lane) * VPT;
            const device T* xph = nh + int(lane) * VPT;

            float res_e[MAX_T][R];
            float res_h[MAX_T][4][R];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < MAX_T; ++t) {
              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) {
                res_e[t][row] = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int s = 0; s < 4; ++s) {
                  res_h[t][s][row] = 0.0f;
                }
              }
            }

            for (int k = 0; k < K_SIZE; k += BLOCK) {
              float xve[MAX_T][VPT];
              float sume[MAX_T];
              float xvh[MAX_T][4][VPT];
              float sumh[MAX_T][4];

              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < count) {
                  sume[t] = qmv_load_vector<T, VPT, 8>(xpe + t * K_SIZE, xve[t]);
                  _Pragma("clang loop unroll(full)")
                  for (int s = 0; s < 4; ++s) {
                    sumh[t][s] = qmv_load_vector<T, VPT, 8>(
                        xph + (t * 4 + s) * K_SIZE, xvh[t][s]);
                  }
                }
              }

              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) {
                float wfe[VPT];
                qmv_unpack_h<VPT, 8>(wse + row * in_vec_size_w, wfe);
                const float se_v = float(sce[row * in_vec_size_g]);
                const float be_v = float(bse[row * in_vec_size_g]);

                float wfh[VPT];
                qmv_unpack_h<VPT, 8>(wsh + row * in_vec_size_w, wfh);
                const float sh_v = float(sch[row * in_vec_size_g]);
                const float bh_v = float(bsh[row * in_vec_size_g]);

                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < MAX_T; ++t) {
                  if (MAX_T == 1 || t < count) {
                    res_e[t][row] += qmv_qdot_unpacked<VPT, 8>(
                        wfe, xve[t], se_v, be_v, sume[t]);
                    _Pragma("clang loop unroll(full)")
                    for (int s = 0; s < 4; ++s) {
                      res_h[t][s][row] += qmv_qdot_unpacked<VPT, 8>(
                          wfh, xvh[t][s], sh_v, bh_v, sumh[t][s]);
                    }
                  }
                }
              }

              wse += BLOCK;
              sce += BLOCK / GS;
              bse += BLOCK / GS;
              wsh += BLOCK;
              sch += BLOCK / GS;
              bsh += BLOCK / GS;
              xpe += BLOCK;
              xph += BLOCK;
            }

            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < MAX_T; ++t) {
              if (MAX_T > 1 && t >= count) { break; }
              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) {
                const int n = out_row + row;
                const T pe = T(simd_sum(res_e[t][row]));
                _Pragma("clang loop unroll(full)")
                for (int s = 0; s < 4; ++s) {
                  const T ph = T(simd_sum(res_h[t][s][row]));
                  if (lane == 0) {
                    y[(size_t(t) * 4 + size_t(s)) * N_SIZE + n] = pe + ph;
                  }
                }
              }
            }
            """,
        header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader,
        ensureRowContiguous: true)
}
