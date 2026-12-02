"""Identify CUDA logical device 0, honoring the instance's visibility settings."""
import ctypes
import json
import sys
import uuid

driver = ctypes.CDLL("libcuda.so.1")


def call(function, *args):
    status = getattr(driver, function)(*args)
    if status:
        raise SystemExit(f"{function} failed with CUDA driver error {status}")


call("cuInit", 0)
device = ctypes.c_int()
call("cuDeviceGet", ctypes.byref(device), 0)
name = ctypes.create_string_buffer(256)
identifier = (ctypes.c_ubyte * 16)()
call("cuDeviceGetName", name, len(name), device)
call("cuDeviceGetUuid", ctypes.byref(identifier), device)


def attribute(number):
    result = ctypes.c_int()
    call("cuDeviceGetAttribute", ctypes.byref(result), number, device)
    return result.value


record = dict(name=name.value.decode(), uuid="GPU-" + str(uuid.UUID(bytes=bytes(identifier))),
              sm_count=attribute(16), compute_capability=[attribute(75), attribute(76)])
print(json.dumps(record, indent=2))
model, sms = ("RTX 5080", 84) if sys.argv[1] == "smoke" else ("RTX 5090", 170)
if (record["name"], record["sm_count"], record["compute_capability"]) != (
        "NVIDIA GeForce " + model, sms, [12, 0]):
    raise SystemExit(f"This run requires a desktop GeForce {model} with {sms} SMs.")
