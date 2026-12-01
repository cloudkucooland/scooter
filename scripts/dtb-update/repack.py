#!/usr/bin/env python3
import struct, sys

with open("resource.img", "rb") as f:
    data = bytearray(f.read())

dtb_magic = b'\xd0\x0d\xfe\xed'
offset = data.find(dtb_magic)

with open("board_new.dtb", "rb") as f:
    new_dtb = f.read()

# Replace the DTB section in the image buffer
old_dtb_size = struct.unpack('>I', data[offset+4:offset+8])[0]

if len(new_dtb) > old_dtb_size:
    print(f"Warning: New DTB ({len(new_dtb)} bytes) is larger than old DTB ({old_dtb_size} bytes).")

data[offset:offset+len(new_dtb)] = new_dtb

with open("resource_modified.img", "wb") as f:
    f.write(data)

print("Created resource_modified.img successfully.")

