# Stream-ordered pressure telemetry for steps that need no intermediate host decision.
function prepare_step_batch!(ws, capacity)
    if ws.step_batch === nothing || length(ws.step_batch.device) < capacity
        host = Vector{ISPHStepRecord}(undef, capacity)
        CUDA.pin(host)
        ws.step_batch = ISPHStepBatch(CuVector{ISPHStepRecord}(undef, capacity), host)
    end
    return ws.step_batch
end

@inline function effective_rtol(base_rtol, previous_relres, completed_solves, dt, dt_base)
    relaxed_rtol = max(base_rtol, min(1e-2, 10.0 * base_rtol))
    if completed_solves > 0 && (!isfinite(previous_relres) || previous_relres > relaxed_rtol)
        return base_rtol
    end
    if completed_solves < 3 || dt < dt_base * (1.0 - 1e-12)
        return relaxed_rtol
    end
    ew_rtol = sqrt(base_rtol * max(previous_relres, base_rtol))
    return clamp(ew_rtol, base_rtol, relaxed_rtol)
end

function _batch_step_params!(params, stamp, records, slot, rtol, dt, stamp_val)
    # Slot one receives the host-computed tolerance. Later steps are never
    # startup or clipped steps and use the previous device residual.
    @inbounds begin
        tol = slot == 1 ? rtol : effective_rtol(rtol, records[slot - 1].residual, 3, dt, dt)
        params[1] = tol * tol
        params[2] = dt
        stamp[1] = stamp_val
    end
    return nothing
end

function _save_step_record!(records, slot, scalars, flags, device_dt, dt)
    @inbounds begin
        b2, r2 = scalars[SC_B2], scalars[SC_LAST_R2]
        status = flags[FL_STATUS]
        rel = status == 3 ? 0.0 : sqrt(max(0.0, Float64(r2)) / Float64(b2))
        records[slot] = ISPHStepRecord(device_dt === nothing ? dt : device_dt[1],
            rel, status == 3 ? Int32(0) : flags[FL_ITERS], status, flags[FL_N_FS])
    end
    return nothing
end

function finish_step_batch!(ws, count, time)
    batch = ws.step_batch
    copyto!(batch.host, 1, batch.device, 1, count)
    ws.readbacks += 1
    for i in 1:count
        step = batch.host[i]
        step.status in (1, 3, 4) && isfinite(step.residual) && isfinite(step.dt) && step.dt > 0 ||
            error("ISPH batch failed at solve $(ws.total_steps + 1): status=$(step.status), residual=$(step.residual), dt=$(step.dt)")
        _record_pcg_result!(ws, Int(step.iterations), step.residual, Int(step.free_surface))
        time += step.dt
    end
    return time, batch.host[count].dt
end
