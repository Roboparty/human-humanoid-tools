from __future__ import annotations

from hhtools.application.runtime import ApplicationPaths, build_application_runtime


def test_isolated_application_paths_keep_every_persistent_root_explicit(tmp_path) -> None:
    paths = ApplicationPaths.isolated(tmp_path)
    runtime = build_application_runtime(paths, max_retained_jobs=4)
    try:
        assert runtime.paths == paths
        assert runtime.state.source_root == paths.source_root
        assert runtime.state.save_dir == paths.save_dir
        assert runtime.state.robot_root == paths.robot_root
        assert runtime.state.job_history.root == paths.job_history_dir.resolve()
        assert runtime.job_settings_store is not None
        assert runtime.job_settings_store.path == paths.job_settings_path.resolve()
        assert runtime.motion_library_settings_store.path == (
            paths.motion_library_settings_path.resolve()
        )
        assert paths.motion_library_root.is_dir()
        assert runtime.services.agent_job_manager.execution_available is True
    finally:
        runtime.scheduler.shutdown(wait=True)
        runtime.lifecycle._cleanup_once()
        runtime.lifecycle.agent_lease.release()


def test_mcp_runtime_can_skip_web_job_history_and_coexist_on_same_save_dir(tmp_path) -> None:
    paths = ApplicationPaths.isolated(tmp_path)
    first = build_application_runtime(
        paths,
        max_retained_jobs=4,
        agent_mcp_available=True,
        agent_rest_available=False,
        enable_web_job_history=False,
    )
    second = build_application_runtime(
        paths,
        max_retained_jobs=4,
        agent_mcp_available=True,
        agent_rest_available=False,
        enable_web_job_history=False,
    )
    try:
        assert first.state.job_history is None
        assert second.state.job_history is None
        assert not paths.job_history_dir.exists()
        assert first.lifecycle.agent_lease.owner_id != second.lifecycle.agent_lease.owner_id
        assert first.services.agent_job_manager.owner_id == first.lifecycle.agent_lease.owner_id
        assert second.services.agent_job_manager.owner_id == second.lifecycle.agent_lease.owner_id
    finally:
        for rt in (first, second):
            rt.scheduler.shutdown(wait=True)
            rt.lifecycle._cleanup_once()
            rt.lifecycle.agent_lease.release()


def test_local_agent_runtime_never_touches_explicit_web_job_history_dir(tmp_path) -> None:
    import asyncio
    import json

    from hhtools.mcp.runtime import LocalRuntimeConfig, local_agent_runtime

    paths = ApplicationPaths.isolated(tmp_path)
    web_runtime = build_application_runtime(paths, max_retained_jobs=4)
    try:
        web_runtime.state.job_history.put(
            {
                "id": "web-live-job",
                "kind": "retarget",
                "status": "running",
                "created_at": 100.0,
                "finished_at": None,
            }
        )

        async def _enter_mcp() -> None:
            async with local_agent_runtime(LocalRuntimeConfig(paths=paths)):
                pass

        asyncio.run(_enter_mcp())

        record_file = paths.job_history_dir / "records" / "web-live-job.json"
        assert json.loads(record_file.read_text(encoding="utf-8"))["status"] == "running"
    finally:
        web_runtime.scheduler.shutdown(wait=True)
        web_runtime.lifecycle._cleanup_once()
        web_runtime.lifecycle.agent_lease.release()
