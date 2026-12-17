// Client for the background job API: start, poll, cancel.

export class JobError extends Error {
  constructor(message, status, detail) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

export class JobCancelledError extends Error {}

export function formatApiError(detail, fallback = "Request failed") {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => `${(item.loc || []).slice(1).join(".")}: ${item.msg}`).join("; ");
  }
  if (!detail || typeof detail !== "object") return fallback;
  const message = typeof detail.message === "string" ? detail.message : fallback;
  const codes = detail.mesh_validation && detail.mesh_validation.failure_codes;
  return Array.isArray(codes) && codes.length ? `${message} (${codes.join(", ")})` : message;
}

/**
 * Start a job of ``kind`` ("extract" or "export") and poll it.
 * Returns ``{ done, cancel }``: ``done`` resolves with the job result and
 * rejects with JobError or JobCancelledError; ``onUpdate`` gets every status
 * and ``onStart`` the job id once the server has it.
 */
export function startJob(kind, body, options = {}) {
  return followJob(kind, null, body, options);
}

/** Poll a job started earlier (by this page before a reload). */
export function resumeJob(kind, jobId, options = {}) {
  return followJob(kind, jobId, null, options);
}

function followJob(kind, existingId, body, { onUpdate = () => {}, onStart = () => {}, interval = 300 } = {}) {
  let jobId = existingId;
  let cancelled = false;
  let stop;
  const stopped = new Promise((_resolve, reject) => { stop = reject; });

  async function poll() {
    const response = await fetch(`/jobs/${jobId}`);
    if (response.status === 404) {
      throw new JobError(`the ${kind} job is no longer on the server (it was restarted, or the job ended over an hour ago)`, 404);
    }
    if (!response.ok) throw new JobError(`lost track of the ${kind} job`, response.status);
    return response.json();
  }

  const run = (async () => {
    let status;
    if (jobId) {
      status = await poll();
    } else {
      const response = await fetch(`/jobs/${kind}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new JobError(formatApiError(payload.detail, `${kind} failed (${response.status})`),
          response.status, payload.detail);
      }
      status = await response.json();
      jobId = status.job_id;
      if (!cancelled) onStart(jobId);
    }
    if (cancelled) fetch(`/jobs/${jobId}`, { method: "DELETE" }).catch(() => {});
    for (;;) {
      if (cancelled) throw new JobCancelledError("cancelled");
      onUpdate(status);
      if (status.status === "done") return status.result;
      if (status.status === "cancelled") throw new JobCancelledError("cancelled");
      if (status.status === "failed") {
        const error = status.error || {};
        throw new JobError(formatApiError(error.detail, `${kind} failed`), error.status_code, error.detail);
      }
      await new Promise((resolve) => { setTimeout(resolve, interval); });
      status = await poll();
    }
  })();

  // Cancelling settles ``done`` at once; the server stops the run on its own.
  const done = Promise.race([run, stopped]);
  run.catch(() => {});
  return {
    done,
    cancel() {
      if (cancelled) return;
      cancelled = true;
      if (jobId) fetch(`/jobs/${jobId}`, { method: "DELETE" }).catch(() => {});
      stop(new JobCancelledError("cancelled"));
    },
  };
}
