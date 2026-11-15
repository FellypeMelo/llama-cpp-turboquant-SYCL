# Intel SYCL CI

The fork keeps one workflow: [tqp-sycl.yml](../.github/workflows/tqp-sycl.yml).

- Relevant pushes and pull requests to `feature/turboquant-kv-cache` run the existing
  TurboQuant dispatch, shell-syntax and missing-dependency checks on one Linux runner.
  Documentation-only changes do not start CI. The job has a 3-minute timeout.
- **Run workflow** also compiles `llama-cli`, `llama-server`, `test-sycl-turbo` and
  `test-sycl-turbo-hd64` with Intel oneAPI on Linux, after the checks pass. This is a
  compile/link check, with a 45-minute timeout and two parallel compiler processes.
- There are no schedules, platform matrices, artifact/cache uploads or automatic releases.
  Checkout is shallow and the workflow token only has read access to repository contents.

GitHub Actions is currently disabled in repository settings. Keeping it disabled consumes no
runner minutes. After publishing this reduced configuration, enable Actions explicitly only
if these checks are wanted. A manual build still consumes runner minutes; the timeouts bound
each job, not monthly usage. Concurrency cancels older runs on the same ref.

Hosted runners do not have an Intel GPU. Run the numerical, head-dim-64, coherence and
quality/performance gates locally before relying on a new build; see
[English](../docs/en/testing.md) / [Portuguese](../docs/pt-BR/testing.md) build instructions.

## Local checks

The existing `ci/run.sh` remains available for local builds and tests:

```bash
mkdir tmp

# CPU-only build
bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with CUDA support
GG_BUILD_CUDA=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with SYCL support
source /opt/intel/oneapi/setvars.sh
GG_BUILD_SYCL=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with MUSA support
GG_BUILD_MUSA=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# etc.
```
