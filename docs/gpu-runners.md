# GPU runners for portex CI

Hosted GitHub runners have no GPU, so the CUDA jobs in `ci.yml` and
`moab.yml` only compile with nvcc and run the host and emulated device paths.
The `gpu` job in `moab.yml` runs the whole suite (including MOAB and the
`pinned+gpu` / `pageable+gpu` executor pairs) on a real NVIDIA GPU. It needs a
runner, and it stays skipped until the repository variable
`PORTEX_GPU_RUNNER` is `true`.

## Options

| Option | What it takes | Notes |
|---|---|---|
| **A. Self hosted Linux machine with an NVIDIA GPU** (recommended here) | a workstation, lab server or cloud VM you control | free; any GPU generation (the job builds for the installed GPU with `CMAKE_CUDA_ARCHITECTURES=native`) |
| B. GitHub hosted GPU "larger runner" | the repository must belong to an organization on the GitHub Team or Enterprise Cloud plan | one size: 4 vCPU, 28 GB RAM, 1 Tesla T4 (16 GB, sm_75); billed per minute, public repositories included |
| C. HPC allocations (LCRC, NERSC, ...) | facility approval | long running GitHub runner processes on login nodes are usually not allowed; facilities tend to offer GitLab CI instead. Check the facility's policy before trying this (speculative, not verified here) |

The repository is **public**. GitHub advises against self hosted runners on
public repositories because a pull request from a fork could run arbitrary
code on your machine. The `gpu` job therefore refuses fork pull requests in
its `if:` condition, and the steps below add the repository level protections.

## A. Self hosted NVIDIA runner, step by step

### 1. Host prerequisites

* Linux x86_64 with an NVIDIA GPU, preferably a machine dedicated to CI and
  isolated from other systems.
* NVIDIA driver: the job's container is CUDA 12.6.3, which needs driver
  **>= 560.35.05** (or **>= 525.60.13** under CUDA 12.x minor version
  compatibility). Check with `nvidia-smi`.
* Docker Engine plus the NVIDIA Container Toolkit (Ubuntu):

  ```bash
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
    && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
      sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  # must print the GPU table:
  docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
  ```

The CUDA toolkit, compilers, MPI and MOAB all come from the job's container
and its conda environment, so nothing else is installed on the host.

### 2. A dedicated runner account

```bash
sudo useradd -m -s /bin/bash ghrunner
sudo usermod -aG docker ghrunner   # docker group access is root equivalent: keep the machine dedicated
```

### 3. Register the runner

On GitHub: **Settings → Actions → Runners → New self-hosted runner → Linux,
x64**. Run the download commands it shows as `ghrunner`, then configure with
the token it shows and the extra label `gpu`:

```bash
./config.sh --url https://github.com/vijaysm/portexe --token <TOKEN> \
            --name "$(hostname)-gpu" --labels gpu --unattended
sudo ./svc.sh install ghrunner && sudo ./svc.sh start   # run as a service
```

The runner then carries the labels `self-hosted, Linux, X64, gpu`, which is
exactly what the job requests. A registration token can also be minted from
the command line: `gh api -X POST repos/vijaysm/portexe/actions/runners/registration-token --jq .token`.

### 4. Repository settings

* **Settings → Actions → General → fork pull request workflows**: choose the
  option that requires approval for all external contributors (the exact
  wording of this setting has changed over time).
* Turn the job on:

  ```bash
  gh variable set PORTEX_GPU_RUNNER --body true -R vijaysm/portexe
  ```

  (or **Settings → Secrets and variables → Actions → Variables**).

### 5. First run and what to check

```bash
gh workflow run moab.yml -R vijaysm/portexe --ref main
```

The job **GPU (self hosted, NVIDIA)** should:

1. print the GPU with `nvidia-smi` inside the container,
2. pass the step "Fail unless the tests see the GPU" (it fails if the test
   suite falls back to host only executor pairs),
3. pass `ctest`, now including the real GPU executor pairs,
4. run `moab_gpu_query` on a 400 × 300 hexagon mesh with `device Cuda:0`.

`core.txt` and `query.txt` are uploaded as the `gpu-output` artifact.

### 6. Hardening and operations

* **Ephemeral runners** are the stronger option for a public repository:
  `config.sh --ephemeral` takes one job and unregisters, so a wrapper (or the
  Actions Runner Controller on Kubernetes) must register a fresh runner per
  job. Registration tokens expire after one hour, so the wrapper needs a
  credential that can mint them.
* One GPU job runs at a time per branch (`concurrency` in the workflow). For
  several GPUs, use several machines or extend the job with per runner
  device selection.
* Prune Docker images occasionally (`docker system prune`); the conda
  environment is cached through the Actions cache.

## AMD GPUs

The same pattern applies with ROCm: amdgpu driver on the host, a
`rocm/dev-ubuntu-*` container started with
`--device=/dev/kfd --device=/dev/dri --group-add video`, a runner label such as
`gpu-amd`, and `-DPORTEX_DEVICE=HIP`. The HIP backend has not been compiled or
run anywhere yet, so the workflow has no AMD job; add one together with a
first HIP compile check.
