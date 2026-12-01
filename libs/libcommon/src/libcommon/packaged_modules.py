# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import importlib
from typing import Any, Callable

import pyarrow.dataset as ds
from datasets.utils.patching import patch_submodule

from libcommon.parquet_compression import raise_if_brotli_compressed

# The Lance decoder reads the variable-width values (image bytes, strings, embeddings) without checking that
# the offsets stored in the file point inside the buffer it reads. On a crafted file, it returns the memory
# located next to that buffer, or it segfaults, and those bytes are then served by the /rows endpoint. The
# leak depends on the format the file was written in, not on the version that reads it, so bumping pylance is
# not a mitigation. The protection is the decoder option "validate_on_decode", and datasets never asks for
# it. It is only available on lance.dataset(): standalone .lance files are read with
# lance.file.LanceFileReader, which takes no read_params at all (checked up to pylance 15.0.0), so they are
# still refused. Keep refusing them until LanceFileReader supports "validate_on_decode", or until the offsets
# are validated upstream.
LANCE_FILE_DISABLED_MESSAGE = (
    "Standalone .lance files are not supported: their offsets are read without validation, and a crafted file "
    "would make the worker return memory it should not read. Turn them into a Lance dataset, with "
    "lance.write_dataset(), to load them here."
)

lance_module = importlib.import_module("datasets.packaged_modules.lance.lance")
_split_generators: Callable[..., Any] = lance_module.Lance._split_generators


def _validated_split_generators(self: Any, *args: Any, **kwargs: Any) -> Any:
    import lance
    import lance.file

    dataset = lance.dataset
    file_reader = lance.file.LanceFileReader

    def _validated_dataset(*args: Any, **kwargs: Any) -> Any:
        read_params: dict[str, Any] = {"validate_on_decode": True, **(kwargs.pop("read_params", None) or {})}
        return dataset(*args, read_params=read_params, **kwargs)

    def _refused_file(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(LANCE_FILE_DISABLED_MESSAGE)

    # The builder does "import lance" and "import lance.file" in its method, so patching the modules for the
    # duration of the call covers every entry point it uses. Refuse in the builder rather than unregistering
    # the format: .lance files keep resolving to this module, so they fail explicitly instead of falling back
    # to whichever module matches the Lance metadata files.
    lance.dataset = _validated_dataset
    lance.file.LanceFileReader = _refused_file
    try:
        return _split_generators(self, *args, **kwargs)
    finally:
        lance.dataset = dataset
        lance.file.LanceFileReader = file_reader


setattr(lance_module.Lance, "_split_generators", _validated_split_generators)


class _BrotliRefusingParquetFileFormat(ds.ParquetFileFormat):  # type: ignore
    def make_fragment(self, *args: Any, **kwargs: Any) -> Any:
        fragment = super().make_fragment(*args, **kwargs)
        raise_if_brotli_compressed(fragment.metadata)
        return fragment


# The Parquet builder and the folder-based builders (for metadata.parquet files) decode the pages with
# ParquetFileFormat().make_fragment(f).to_batches(), so check the codecs in the footer of each file first.
for module_name in [
    "datasets.packaged_modules.parquet.parquet",
    "datasets.packaged_modules.folder_based_builder.folder_based_builder",
]:
    patch_submodule(
        importlib.import_module(module_name), "pyarrow.dataset.ParquetFileFormat", _BrotliRefusingParquetFileFormat
    ).start()
