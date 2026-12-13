import unittest
from src.compression import vb_encode_number, vb_decode, gamma_encode_number, gamma_decode, to_gaps


class CompressionTests(unittest.TestCase):
    def test_variable_byte(self):
        values = [1, 2, 5, 128, 300]
        encoded = b"".join(vb_encode_number(value) for value in values)
        self.assertEqual(vb_decode(encoded), values)

    def test_gamma(self):
        values = [1, 2, 3, 5, 10]
        bits = "".join(gamma_encode_number(value) for value in values)
        self.assertEqual(gamma_decode(bits), values)

    def test_gaps(self):
        self.assertEqual(to_gaps([2, 5, 9]), [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
