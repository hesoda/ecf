import math
import os
import resource
import threading

from gurobipy import GRB


_LINUX_RSS_SCALE_KB = 1024.0 * 1024.0


def _normalize_value(value):
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6f}"
    return value


def _emit(prefix, fields):
    print(prefix + " " + " ".join(f"{key}={_normalize_value(value)}" for key, value in fields.items()))


def _safe_attr(model, name, default=None):
    try:
        return getattr(model, name)
    except Exception:
        return default


def _read_linux_rss_gb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fin:
            for line in fin:
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                    return rss_kb / _LINUX_RSS_SCALE_KB
    except Exception:
        return None
    return None


def get_process_peak_rss_gb():
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_maxrss / _LINUX_RSS_SCALE_KB
    except Exception:
        return None


def get_process_rss_gb():
    return _read_linux_rss_gb()


def configure_gurobi_model(
    model,
    solver_name,
    memory_limit_gb=None,
    log_to_console=None,
    dual_simplex=False,
    model_family="lp",
):
    if memory_limit_gb is not None:
        if memory_limit_gb <= 0:
            raise ValueError("gurobi_mem_limit_gb must be positive")
        model.Params.SoftMemLimit = float(memory_limit_gb)

    lp_method = None
    node_method = None
    if dual_simplex:
        model.Params.Method = 1
        lp_method = 1
        if model_family == "mip":
            model.Params.NodeMethod = 1
            node_method = 1

    if log_to_console is not None:
        model.Params.LogToConsole = int(log_to_console)
    _emit(
        "GUROBI_RESOURCE_CONFIG",
        {
            "solver": solver_name,
            "soft_mem_limit_gb": memory_limit_gb,
            "log_to_console": log_to_console,
            "dual_simplex_requested": int(bool(dual_simplex)),
            "model_family": model_family,
            "lp_method": lp_method,
            "node_method": node_method,
        },
    )


def log_memory_snapshot(phase, solver_name, model=None, extra_fields=None):
    fields = {
        "solver": solver_name,
        "phase": phase,
        "process_rss_gb": get_process_rss_gb(),
        "process_peak_rss_gb": get_process_peak_rss_gb(),
    }
    if model is not None:
        fields["gurobi_mem_gb"] = _safe_attr(model, "MemUsed")
        fields["gurobi_max_mem_gb"] = _safe_attr(model, "MaxMemUsed")
        fields["status"] = _safe_attr(model, "Status")
        fields["vars"] = _safe_attr(model, "NumVars")
        fields["constrs"] = _safe_attr(model, "NumConstrs")
        fields["nnz"] = _safe_attr(model, "NumNZs")
    if extra_fields:
        fields.update(extra_fields)
    _emit("MEMORY_DIAGNOSTICS", fields)


class _PeriodicMemorySampler:
    def __init__(self, solver_name, interval_sec):
        self.solver_name = solver_name
        self.interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        if self.interval_sec is None or self.interval_sec <= 0:
            return
        self._thread = threading.Thread(
            target=self._run,
            name=f"mem-sampler-{self.solver_name}",
            daemon=True,
        )
        self._thread.start()

    def _run(self):
        while not self._stop_event.wait(self.interval_sec):
            log_memory_snapshot("optimize_poll", self.solver_name)

    def stop(self):
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=max(1.0, self.interval_sec + 1.0))


def _diagnostic_callback(model, where):
    try:
        if where == GRB.Callback.PRESOLVE:
            model._diagnostics["presolve_rows_removed"] = model.cbGet(GRB.Callback.PRE_ROWDEL)
            model._diagnostics["presolve_cols_removed"] = model.cbGet(GRB.Callback.PRE_COLDEL)
        elif where == GRB.Callback.MIP:
            nodes = model.cbGet(GRB.Callback.MIP_NODCNT)
            if nodes <= 0.0:
                model._diagnostics["root_incumbent"] = model.cbGet(GRB.Callback.MIP_OBJBST)
                model._diagnostics["root_bound"] = model.cbGet(GRB.Callback.MIP_OBJBND)
                model._diagnostics["root_cuts"] = model.cbGet(GRB.Callback.MIP_CUTCNT)
    except Exception:
        pass


def optimize_with_diagnostics(model, solver_name, memory_log_interval_sec=30.0, callback=None):
    if memory_log_interval_sec is not None and memory_log_interval_sec < 0:
        raise ValueError("memory_log_interval_sec must be non-negative")

    model._diagnostics = {}
    sampler = _PeriodicMemorySampler(solver_name, memory_log_interval_sec)
    log_memory_snapshot("optimize_start", solver_name, model=model)
    sampler.start()
    use_callback = os.environ.get("GUROBI_DIAGNOSTIC_CALLBACK") == "1"
    try:
        if callback is not None and use_callback:
            def combined(m, where):
                callback(m, where)
                _diagnostic_callback(m, where)
            model.optimize(combined)
        elif callback is not None:
            model.optimize(callback)
        elif use_callback:
            model.optimize(_diagnostic_callback)
        else:
            model.optimize()
    finally:
        sampler.stop()
        log_memory_snapshot("optimize_end", solver_name, model=model)

    diag = model._diagnostics
    incumbent = diag.get("root_incumbent")
    bound = diag.get("root_bound")
    root_gap = None
    if incumbent is not None and bound is not None and math.isfinite(incumbent):
        root_gap = abs(incumbent - bound) / max(1.0, abs(incumbent))

    if _safe_attr(model, "Status") == GRB.OPTIMAL and _safe_attr(model, "NodeCount", 0.0) <= 1.0:
        incumbent = _safe_attr(model, "ObjVal")
        bound = _safe_attr(model, "ObjBound")
        root_gap = _safe_attr(model, "MIPGap", 0.0)

    fields = {
        "solver": solver_name,
        "status": _safe_attr(model, "Status"),
        "runtime_sec": _safe_attr(model, "Runtime"),
        "nodes": _safe_attr(model, "NodeCount"),
        "root_gap": root_gap,
        "root_incumbent": incumbent,
        "root_bound": bound,
        "presolve_rows_removed": diag.get("presolve_rows_removed"),
        "presolve_cols_removed": diag.get("presolve_cols_removed"),
        "cuts": diag.get("root_cuts", 0),
        "gurobi_mem_gb": _safe_attr(model, "MemUsed"),
        "gurobi_max_mem_gb": _safe_attr(model, "MaxMemUsed"),
    }
    _emit("GUROBI_DIAGNOSTICS", fields)
    return fields


def require_optimal(model, solver_name):
    status = _safe_attr(model, "Status")
    if status == GRB.OPTIMAL:
        return

    diagnostics = {
        "solver": solver_name,
        "status": status,
        "runtime_sec": _safe_attr(model, "Runtime"),
        "sol_count": _safe_attr(model, "SolCount"),
        "obj_val": _safe_attr(model, "ObjVal"),
        "obj_bound": _safe_attr(model, "ObjBound"),
        "mip_gap": _safe_attr(model, "MIPGap"),
        "gurobi_mem_gb": _safe_attr(model, "MemUsed"),
        "gurobi_max_mem_gb": _safe_attr(model, "MaxMemUsed"),
        "process_rss_gb": get_process_rss_gb(),
        "process_peak_rss_gb": get_process_peak_rss_gb(),
    }
    _emit("GUROBI_FAILURE", diagnostics)
    raise RuntimeError(
        f"{solver_name} did not reach OPTIMAL status: "
        f"status={status}, sol_count={diagnostics['sol_count']}, "
        f"gurobi_max_mem_gb={diagnostics['gurobi_max_mem_gb']}"
    )
