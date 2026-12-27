"""Check effective APFS ACL grants on the private authority ancestry."""

from __future__ import annotations

import ctypes
import errno
import os
from functools import cache

_POINTER = ctypes.c_void_p
# Add files/subdirectories, delete or delete children, and change attributes,
# extended attributes, security or ownership. See Darwin <sys/acl.h>.
_MUTATION = 4 | 16 | 32 | 64 | 256 | 1024 | 4096 | 8192


@cache
def _acl_api() -> ctypes.CDLL:
    api = ctypes.CDLL(None, use_errno=True)
    for name, arguments, result in (
        ("acl_get_fd_np", [ctypes.c_int, ctypes.c_int], _POINTER),
        ("acl_get_entry", [_POINTER, ctypes.c_int, _POINTER], ctypes.c_int),
        ("acl_get_tag_type", [_POINTER, _POINTER], ctypes.c_int),
        ("acl_get_flagset_np", [_POINTER, _POINTER], ctypes.c_int),
        ("acl_get_flag_np", [_POINTER, ctypes.c_int], ctypes.c_int),
        ("acl_get_permset_mask_np", [_POINTER, _POINTER], ctypes.c_int),
        ("acl_get_qualifier", [_POINTER], _POINTER),
        ("acl_free", [_POINTER], ctypes.c_int),
        ("mbr_uid_to_uuid", [ctypes.c_uint32, _POINTER], ctypes.c_int),
    ):
        call = getattr(api, name)
        call.argtypes, call.restype = arguments, result
    return api


@cache
def _account_uuid(uid: int) -> bytes:
    value = ctypes.create_string_buffer(16)
    status = _acl_api().mbr_uid_to_uuid(uid, value)
    if status:
        raise OSError(status, "Could not identify the private storage owner.")
    return value.raw


def check_acl(descriptor: int, *, private: bool) -> None:
    api = _acl_api()
    acl = api.acl_get_fd_np(descriptor, 0x100)  # ACL_TYPE_EXTENDED
    if not acl:
        error = ctypes.get_errno()
        if error == errno.ENOENT:  # No extended ACL on this object.
            return
        raise OSError(error, "Could not read the private directory ACL.")
    try:
        entry = _POINTER()
        index = 0  # ACL_FIRST_ENTRY; a valid iteration ends with EINVAL on Darwin.
        while api.acl_get_entry(acl, index, ctypes.byref(entry)) == 0:
            index = -1  # ACL_NEXT_ENTRY
            tag, flags, permissions = ctypes.c_int(), _POINTER(), ctypes.c_uint64()
            if api.acl_get_tag_type(entry, ctypes.byref(tag)):
                raise OSError(ctypes.get_errno(), "Could not read the ACL entry type.")
            if tag.value == 2:  # ACL_EXTENDED_DENY
                continue
            if tag.value != 1 or api.acl_get_flagset_np(entry, ctypes.byref(flags)):
                raise OSError(errno.ENOTSUP, "Unsupported grant on private storage.")
            inherited_only = api.acl_get_flag_np(flags, 0x100)
            if inherited_only < 0:
                raise OSError(ctypes.get_errno(), "Could not read ACL inheritance.")
            if inherited_only and not private:
                continue
            if api.acl_get_permset_mask_np(entry, ctypes.byref(permissions)):
                raise OSError(ctypes.get_errno(), "Could not read the ACL permissions.")
            if not private and not (permissions.value & _MUTATION):
                continue
            qualifier = api.acl_get_qualifier(entry)
            if not qualifier:
                raise OSError(
                    ctypes.get_errno(), "Could not identify the ACL recipient."
                )
            try:
                if ctypes.string_at(qualifier, 16) not in {
                    _account_uuid(0),
                    _account_uuid(os.geteuid()),
                }:
                    raise PermissionError(
                        "An ACL on private project storage grants access to another account."
                    )
            finally:
                api.acl_free(qualifier)
        if ctypes.get_errno() != errno.EINVAL:
            raise OSError(ctypes.get_errno(), "Could not enumerate the private ACL.")
    finally:
        api.acl_free(acl)
