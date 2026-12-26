# Source patch transport

The named source-v1.patch, source-v2.patch and source-v3.patch bodies in the records are stored losslessly as source-v1.patch.gz, source-v2.patch.gz and source-v3.patch.gz. Each archive was tested and its decoded bytes compared whole with the original before moving redundant uncompressed working copies to /tmp/annul-native-frame-parent-retained-source-vN.patch. No source content was removed. The hashes in the records identify the decoded patch bytes, not the gzip container.

For reproduction, decode the desired archive to a patch, verify its recorded SHA256, then apply it to clean annul@b77de8d. Compression preserves patch context whitespace exactly rather than confusing that data with whitespace in newly edited source.
