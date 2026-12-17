#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""flash_attention_lowmem.slang against flash_attention.slang: the same arithmetic in less shared memory.

The V tile shares storage with the K tile, so the V load must come after a barrier that ends the score step's reads of K,
and a second barrier must end the V load before the update reads it. Removing either barrier is a race the device may or
may not show, so the source is checked for them by position. Shared-memory sizes are summed from the declarations.

Run:  python3 -m unittest test_flash_attention_lowmem   (from this directory)
"""

import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BARRIER = "GroupMemoryBarrierWithGroupSync();"
LIMIT = 32768


def source(name: str) -> str:
    return (HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


def shared_bytes(src: str) -> int:
    total = 0
    for m in re.finditer(r"^groupshared float \w+\[([^\]]+)\];", src, re.M):
        expr = m.group(1).replace("BR", "16").replace("BC", "16").replace("D_MAX", "128")
        total += 4 * eval(expr, {"__builtins__": {}})  # a product of integer literals, from the declaration above
    return total


class LowMem(unittest.TestCase):
    old = source("flash_attention.slang")
    new = source("flash_attention_lowmem.slang")

    def test_shared_memory_sizes(self):
        self.assertEqual(shared_bytes(self.old), 33920)
        self.assertEqual(shared_bytes(self.new), 25728)
        self.assertLessEqual(shared_bytes(self.new), LIMIT)

    def test_exactly_one_more_barrier(self):
        self.assertEqual(self.new.count(BARRIER), self.old.count(BARRIER) + 1)

    def test_v_load_sits_between_two_barriers(self):
        load = self.new.index("// 3b'. Load V block")
        update = self.new.index("// 3c. Online softmax")
        scores = self.new.index("// 3b. Compute S_ij")
        self.assertLess(scores, load)
        self.assertLess(load, update)
        # a barrier between the score step and the V load, and one between the V load and the update
        self.assertIn(BARRIER, self.new[scores:load])
        self.assertIn(BARRIER, self.new[load:update])
        # the V load writes tile_k and reads v_buf; the update reads tile_k, and no tile_v is left
        self.assertNotIn("tile_v", self.new.replace("// ", "//"), "tile_v must be gone")
        seg = self.new[load:update]
        self.assertIn("v_buf[", seg)
        self.assertNotIn("k_buf[", seg)

    def test_arithmetic_lines_are_those_of_the_old_kernel(self):
        # every line of the update and score steps is unchanged, except that tile_v became tile_k
        def body(s, a, b):
            return s[s.index(a):s.index(b)].replace("tile_v", "tile_k")
        self.assertEqual(body(self.old, "// 3b. Compute S_ij", "// 3c. Online softmax"),
                         body(self.new, "// 3b. Compute S_ij", "// 3b'. Load V block"))
        self.assertEqual(body(self.old, "// 3c. Online softmax", "// 4. Finalize"),
                         body(self.new, "// 3c. Online softmax", "// 4. Finalize"))


if __name__ == "__main__":
    unittest.main()
