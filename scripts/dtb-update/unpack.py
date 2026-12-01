#!/usr/bin/env python3
import struct, os, sys

with open("resource.img", "rb") as f:
    header = f.read(4)
    if header != b'RSCE':
        print("Not a valid Rockchip RSCE resource image!")
        sys.exit(1)
    
    f.seek(0)
    data = f.read()

# Search for the DTB magic bytes in the binary (0xd00dfeed)
dtb_magic = b'\xd0\x0d\xfe\xed'
offset = data.find(dtb_magic)

if offset == -1:
    print("Could not find DTB magic bytes in resource.img")
    sys.exit(1)

# Get total DTB size from its header (big-endian uint32 at offset + 4)
dtb_size = struct.unpack('>I', data[offset+4:offset+8])[0]
print(f"Found DTB at offset {hex(offset)} with size {dtb_size} bytes.")

with open("board.dtb", "wb") as dtb_out:
    dtb_out.write(data[offset:offset+dtb_size])

print("Extracted to board.dtb successfully.")

