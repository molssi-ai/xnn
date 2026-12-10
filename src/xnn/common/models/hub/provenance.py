"""A provenance note next to files of other projects downloaded into the cache.

xnn does not ship the parameters of other programs, nor upstream datasets. It
downloads them on first use and writes ``LICENSE.txt`` beside them, which names
the project, the release, the source of the files and the license they are
distributed under. The first time, it also warns the user that using the files
means accepting that license.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

NOTE = "LICENSE.txt"


class ParameterLicenseWarning(UserWarning):
    """Files of another project were placed in the cache: its license applies to them."""


def write_license_note(folder: Path, program: str, release: str, source: str, license_name: str,
                       license_urls: Sequence[str], kind: str = "parameter files") -> Path:
    """Write the provenance note of a cache folder, unless it is already there with the same text;
    the first time, warn that the license of the project applies to the files.

    Parameters
    ----------
    folder : Path
        The cache folder that holds the downloaded files.
    program, release : str
        The project the files belong to and its release.
    source : str
        Where the files were downloaded from.
    license_name : str
        Identifier of the license of the project.
    license_urls : sequence of str
        Where the full license text is found.
    kind : str, optional
        What the files are, by default ``"parameter files"``.

    Returns
    -------
    Path
        The note.
    """
    text = "\n".join([
        f"The files in this folder are {kind} of {program} {release}.",
        f"xnn downloaded them from {source}",
        "on first use. They are not part of xnn and are not covered by its license.",
        f"{program} is distributed under {license_name}; the full text is at",
        *[f"  {url}" for url in license_urls],
        ""])
    path = Path(folder) / NOTE
    try:
        first = not path.exists()
        if first or path.read_text() != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    except OSError:  # a read-only cache: the files are usable without the note
        return path
    if first:
        warnings.warn(f"{kind.capitalize()} of {program} {release} were downloaded from {source} "
                      f"into {path.parent}. They are distributed under {license_name}; by using them "
                      f"you accept its terms (see {path}).",
                      ParameterLicenseWarning, stacklevel=3)
    return path
