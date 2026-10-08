"""
Tag resolution: stored fingerprints -> live topological face tags.

This module is the single hard-fail gate between "we have geometry" and "we know
where the boundary conditions go". Everything downstream assumes the mapping it
produces is correct, so it is the last point at which a mistake is cheap.
"""

from pathlib import Path

from core.logging_setup import PipelineError, get_logger
from tagging import fingerprint
from tagging import paths as tag_paths

log = get_logger(__name__)


def resolve_project_tags(
    gmsh,
    run_dir: Path,
    required_tags: set[str],
    allow_ambiguous: bool = False,
) -> dict[str, tuple[int, list[int]]]:
    """
    Load the run's tag manifest and resolve it against the current geometry.

    Args:
        gmsh: Gmsh module with geometry imported and synchronised.
        run_dir: The run folder that holds the tag manifest.
        required_tags: Tag names the run configuration actually refers to. Every
            one of these must be present in the manifest.
        allow_ambiguous: Debugging flag, forwarded to the resolver.

    Returns:
        Mapping of tag name to (dimension, list of topological tags).

    Raises:
        PipelineError: If the manifest is missing entries the run needs, or if
            any fingerprint fails to resolve to exactly one face.
    """
    manifest_path = tag_paths.require_manifest(run_dir)
    manifest = fingerprint.load_manifest(manifest_path)

    manifest_tags = set(manifest["tags"])
    missing = required_tags - manifest_tags
    if missing:
        raise PipelineError(
            f"The run configuration refers to tag(s) {sorted(missing)} which are not in "
            f"{manifest_path}. Manifest contains: {sorted(manifest_tags)}. "
            f"Re-run the tagging step to add them."
        )

    unused = manifest_tags - required_tags
    if unused:
        log.info("Manifest tags not used by this run: %s", sorted(unused))

    resolved = fingerprint.resolve_tags(gmsh, manifest, allow_ambiguous=allow_ambiguous)
    log.info("All %d fingerprint(s) resolved successfully.", len(resolved))
    return resolved
