import unittest

import config


class ConfigTest(unittest.TestCase):
    def test_current_config_is_valid(self):
        config.validate()                                   # 오류가 나지 않아야 함

    def test_threshold_order(self):
        self.assertLess(config.LIMIT_SEC, config.PULL_OVER_SEC)
        self.assertLess(config.PULL_OVER_SEC, config.ASLEEP_SEC)

    def test_bad_order_is_rejected(self):
        old = config.ASLEEP_SEC
        try:
            config.ASLEEP_SEC = 1.0
            with self.assertRaises(ValueError):
                config.validate()
        finally:
            config.ASLEEP_SEC = old


if __name__ == "__main__":
    unittest.main()
