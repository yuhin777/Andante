"""Writer visibility, cancellation and failure at the request join."""

import unittest

from sm120.model.frontend.dma import RequestJoin


class TestLaunchLifetime(unittest.TestCase):
    def test_all_writers_visible_before_success(self):
        event = RequestJoin(2)
        event.admit(0)
        event.retire(0, drained=True, visible=True)
        self.assertIsNone(event.join())
        event.admit(1)
        for drained, visible in ((False, True), (True, False)):
            with self.assertRaises(ValueError):
                event.retire(1, drained=drained, visible=visible)
        self.assertIsNone(event.join())
        event.retire(1, drained=True, visible=True)
        self.assertEqual(event.join(), "success")
        with self.assertRaises(ValueError):
            event.join(cancel=True)

    def test_abort_waits_for_accepted_tiles_only(self):
        for fault in (True, False):
            event = RequestJoin(3)
            event.admit(0)
            event.admit(1)
            self.assertIsNone(event.join(cancel=True))
            with self.assertRaises(ValueError):
                event.admit(2)
            event.retire(1, drained=True, visible=False, fault=fault)
            self.assertIsNone(event.join())
            with self.assertRaises(ValueError):
                event.retire(1, drained=True, visible=False)
            event.retire(0, drained=True, visible=False)
            self.assertEqual(event.join(cancel=True), "error" if fault else "cancelled")
        self.assertEqual(RequestJoin().join(fault=True, cancel=True), "error")
