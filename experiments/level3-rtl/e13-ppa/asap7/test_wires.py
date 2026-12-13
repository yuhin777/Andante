"""Check held-bus transitions, FP4 packing and independently scheduled Q slots."""
import random
import unittest

from wires import Bus, issue_queries, vector


class WireTest(unittest.TestCase):
    def test_first_word_and_wrap(self):
        bus = Bus()
        bus.send([3, 1, 4], 3)
        # Each copy raises two low bits and then bit 2. Holding 4 adds no edge.
        self.assertEqual(bus, Bus(previous=4, rises=9, updates=9))
        bus.send([4] * 128)
        bus.send([], 0)
        self.assertEqual(bus, Bus(previous=4, rises=9, updates=137))
        bus.send([5])
        self.assertEqual(bus.rises, 10)

    def test_q_order_across_masked_tiles(self):
        rng = random.Random(0x512)
        bus = Bus()
        prev = rises = updates = 0
        for bounds in ((16, 16), (16, 17), (3, 4), (0, 1)):
            words = [rng.getrandbits(512) for _ in range(128)]
            issue_queries(bus, words, bounds)
            # Evaluate the score RTL's slot slices, skipping inactive row slots.
            for key in range(max(bounds)):
                for slot in range(128):
                    row = slot & 1
                    if key >= bounds[row]:
                        continue
                    head = ((slot >> 4) << 3) | (slot & 6) | int((slot & 8) == 0)
                    word = words[64*row + head]
                    rises += (word & (word ^ prev)).bit_count()
                    prev = word
                    updates += 1
            self.assertEqual(bus, Bus(prev, rises, updates))

    def test_block_packing(self):
        for stride in (1088, 1152):
            image = bytearray(2*stride)
            image[15*32] = 1
            image[1023] = 128
            image[1024] = 255
            image[stride] = 2
            image[stride+512] = 4
            self.assertEqual(vector(image, 0, 15, stride), 1 | (1 << 511))
            self.assertEqual(vector(image, 0, 16, stride), 2 | (4 << 256))
            with self.assertRaises(ValueError):
                vector(image, 0, 32, stride)


if __name__ == "__main__":
    unittest.main()
