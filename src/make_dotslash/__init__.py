from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import _TemporaryFileWrapper
from typing import Annotated, Final, Generator, Protocol

import msgspec
import typer
from msgspec.json import encode


class Asset(msgspec.Struct, frozen=True):
    name: str
    browser_download_url: str
    state: str
    size: int


class Release(msgspec.Struct, frozen=True):
    name: str
    tag_name: str
    draft: bool
    prerelease: bool
    assets: list[Asset]


class CargoDistManifest(msgspec.Struct, frozen=True):
    dist_version: str
    releases: list[CargoDistRelease]
    artifacts: dict[str, CargoDistArtifact]


class CargoDistRelease(msgspec.Struct, frozen=True):
    app_name: str
    app_version: str
    artifacts: list[str]
    hosting: dict[str, CargoDistHosting]


class CargoDistHosting(msgspec.Struct, frozen=True):
    artifact_base_url: str
    artifact_download_path: str
    owner: str
    repo: str


class CargoDistArtifact(msgspec.Struct, frozen=True):
    name: str
    kind: str
    checksum: str | None = None
    target_triples: list[str] | None = None
    assets: list[CargoDistAsset] | None = None


class CargoDistAsset(msgspec.Struct, frozen=True):
    id: str
    name: str
    path: str
    kind: str


class _Response(Protocol):
    def info(self) -> dict[str, str]: ...

    @property
    def status(self) -> int | None: ...


class Response(_Response, _TemporaryFileWrapper):
    pass


@contextmanager
def request(url: str) -> Generator[Response, None, None]:
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response:
        yield response


def fetch_github_release(repo: str, release: str | None) -> Release:
    if release is None:
        release = "latest"
    else:
        release = f"tags/{release}"
    with request(f"https://api.github.com/repos/{repo}/releases/{release}") as response:
        if response.status != 200:
            raise RuntimeError(f"Failed to fetch release info: {response.status}")
        release_data = msgspec.json.decode(response.read(), type=Release)
        return release_data


# https://dotslash-cli.com/docs/dotslash-file/#artifact-format
ALLOWED_EXTENSIONS = ["tar.bz2", "tar.gz", "tar.xz", "tar.zst", "tar", "zip"]


def err_msg(msg: str) -> None:
    print(msg, file=sys.stderr)


CARGO_DIST_TRIPLE_TO_DOTSLASH_PLATFORM: Final = {
    "aarch64-apple-darwin": "macos-aarch64",
    "x86_64-apple-darwin": "macos-x86_64",
    "aarch64-pc-windows-msvc": "windows-aarch64",
    "x86_64-pc-windows-msvc": "windows-x86_64",
    "aarch64-unknown-linux-gnu": "linux-aarch64",
    "x86_64-unknown-linux-gnu": "linux-x86_64",
}


class DotslashDescriptor(msgspec.Struct, frozen=True):
    name: str
    platforms: dict[str, DotslashPlatform]


class DotslashPlatform(msgspec.Struct, frozen=True, omit_defaults=True):
    size: int
    hash: str
    digest: str
    format: str
    path: str
    providers: list[DotslashProvider]
    arg0: str | None = None


type DotslashProvider = DotslashGithubProvider | DotslashHttpProvider


class DotslashGithubProvider(msgspec.Struct, frozen=True, tag="github-release"):
    repo: str
    tag: str
    name: str


class DotslashHttpProvider(
    msgspec.Struct, frozen=True, tag="http"
):  # Note: this is technically untagged in the dotslash schema
    url: str


@lru_cache
def get_size_and_digest(url: str) -> tuple[int, str]:
    with request(url) as response:
        if response.status != 200:
            raise RuntimeError(f"Failed to fetch asset: {response.status}")
        asset_bytes = response.read()
        sha256 = hashlib.sha256()
        sha256.update(asset_bytes)
        digest = sha256.hexdigest()
        return len(asset_bytes), digest


def handle_cargo_dist_manifest(manifest_bytes: bytes) -> dict[str, DotslashDescriptor]:
    manifest = msgspec.json.decode(manifest_bytes, type=CargoDistManifest)
    release = manifest.releases[0]
    if "github" not in release.hosting:
        err_msg(f"Unsupported hosting type: {release.hosting}")
        raise ValueError(f"Unsupported hosting types: {list(release.hosting.keys())}")
    hosting = release.hosting["github"]
    by_name: dict[str, dict[str, DotslashPlatform]] = defaultdict(lambda: dict())
    for artifact in manifest.artifacts.values():
        if artifact.kind != "executable-zip":
            continue
        if artifact.target_triples is None:
            continue
        if not artifact.assets or not any(
            asset.kind == "executable" for asset in artifact.assets
        ):
            err_msg(f"No executable assets found for {artifact.name}")
            continue
        for triple in artifact.target_triples:
            if triple not in CARGO_DIST_TRIPLE_TO_DOTSLASH_PLATFORM:
                continue
            platform = CARGO_DIST_TRIPLE_TO_DOTSLASH_PLATFORM[triple]
            extension = None
            for ext in ALLOWED_EXTENSIONS:
                if artifact.name.endswith(ext):
                    extension = ext
            if extension is None:
                err_msg(
                    f"Asset for {platform=} isn't supported by dotslash: {artifact.name}"
                )
                continue

            for asset in artifact.assets:
                if asset.kind != "executable":
                    continue
                if platform in by_name[asset.name]:
                    err_msg(f"Duplicate asset for {platform=} {asset.name}.")
                    continue
                size, digest = get_size_and_digest(
                    f"{hosting.artifact_base_url}{hosting.artifact_download_path}/{artifact.name}"
                )
                by_name[asset.name][platform] = DotslashPlatform(
                    size=size,
                    hash="sha256",
                    digest=digest,
                    format=extension,
                    path=f"{artifact.name.removesuffix(f'.{extension}')}/{asset.path}",
                    providers=[
                        DotslashGithubProvider(
                            repo=f"{hosting.owner}/{hosting.repo}",
                            tag=Path(hosting.artifact_download_path).name,
                            name=artifact.name,
                        )
                    ],
                )

    return {
        name: DotslashDescriptor(
            name=f"{name}-{release.app_version}",
            platforms=platforms,
        )
        for name, platforms in by_name.items()
    }


def main(
    repo: str,
    output: Annotated[Path, typer.Option(help="Output directory")],
    release: Annotated[
        str | None, typer.Option(help="Release tag - defaults to latest")
    ] = None,
) -> None:
    rel = fetch_github_release(repo, release)
    descriptors = {}
    for asset in rel.assets:
        if asset.name == "dist-manifest.json":
            # this is a cargo-dist generated release
            with request(asset.browser_download_url) as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Failed to fetch cargo-dist manifest: {response.status}"
                    )
                descriptors = handle_cargo_dist_manifest(response.read())
            break
    if not descriptors:
        err_msg("Unable to construct dotslash descriptors")
        raise typer.Exit(1)
    output.mkdir(parents=True, exist_ok=True)
    for name, descriptor in descriptors.items():
        contents = b"\n".join([b"#!/usr/bin/env dotslash", b"", encode(descriptor)])
        descriptor_path = output / name
        descriptor_path.write_bytes(contents)
        descriptor_path.chmod(0o755)
        print(f"Wrote {descriptor_path}")


def invoke_main() -> None:
    typer.run(main)


if __name__ == "__main__":
    invoke_main()
