### Env setup

**You own a reproducible container environment that lives in the repo.** For creating the project's `docker/` folder, or changing its image, mounts, or dependencies (rule 14). Every build, run, and recreate is an environment change and needs the owner's approval.

1. Read what the environment must hold: the project's dependency files (`pyproject.toml`, `requirements*.txt`, an existing Dockerfile or conda file), its imports, and the host's GPU model and driver (`nvidia-smi`). An older environment folder outside the repo is a source to port from, and stays where it is unless the owner asks to move it.
2. Draft `docker/Dockerfile`:
   - A CUDA base image the host driver supports and whose wheels have kernels for the GPU architecture. Say why you picked it.
   - A uv venv at `/opt/<project>-venv`, outside the bind-mounted source, put on `PATH`.
   - torch and torchvision in their own layer, from the matching CUDA wheel index, before the other dependencies, so a dependency change doesn't rebuild torch.
   - The rest pinned from the project's lock or dependency file. No source code copied in, because the source is mounted.
   - No secrets or API keys. Credentials come from the environment at run time. Offline defaults such as `WANDB_MODE=offline` are fine.
3. Draft `docker/Makefile`:
   - `-include local.mk` near the top, then every image name, container name, GPU list, and host path as a `?=` variable. Committed defaults are portable: `SOURCE_DIR ?= $(abspath $(CURDIR)/..)`, `RUNS_DIR ?= $(SOURCE_DIR)/runs`, `GPU_DEVICES ?= all`.
   - Separate mounts for source (read-write), raw data (`:ro`), and runs and checkpoints (on the large volume).
   - Targets: `help` (the default), `build`, `run`, `up`, `remount`, `recreate`, `shell`, `gpu-check`, `runtime-check`, `status`, `logs`, `stop`, `remove`, and `preflight`, which only warns about missing data or checkpoints and never fails.
   - `run` refuses when the container exists. `remount` replaces the container without rebuilding, and `recreate` rebuilds and then remounts.
   - `runtime-check` asserts the mounts, the project's key imports, and that the visible GPU count matches `GPU_DEVICES`.
   - Auxiliary work such as preprocessing or a database runs as its own container and target group (`prep-*`, `db-*`), from the same image where it can, so it never competes with the training container.
4. Write `docker/local.mk.example` with every machine-specific variable commented out. Add `docker/local.mk` to `.gitignore`. Add a `.dockerignore` that excludes runs, data, checkpoints, `.venv`, and `.git` from the build context.
5. Fill in the owner's `docker/local.mk` for this machine, never the committed defaults.
6. Ask to run `make -C docker build`, then `run`, then `runtime-check`, with the image size and build time. Each must pass before the next.
7. Ask to commit `docker/`, `.gitignore`, and `.dockerignore`, without `local.mk`.

**Reply:** the base image and why, the files written, the variables the owner set in `local.mk`, and the `runtime-check` output.
