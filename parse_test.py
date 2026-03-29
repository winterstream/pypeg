import unittest
import pypeg as p


class TestPyPEG(unittest.TestCase):
    def test_token(self):
        parser = p.token("hello")
        res = parser(p.ps("hello world"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "hello")
        self.assertEqual(res.remaining.index, 5)
        self.assertEqual(res.ast, "hello")

    def test_sequence(self):
        parser = p.sequence(p.token("hello"), p.token(" "), p.token("world"))
        res = parser(p.ps("hello world"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "hello world")
        self.assertEqual(res.ast, ["hello", " ", "world"])

    def test_choice(self):
        parser = p.choice(p.token("hello"), p.token("hi"))
        res1 = parser(p.ps("hello"))
        self.assertIsNotNone(res1)
        self.assertEqual(res1.matched, "hello")
        res2 = parser(p.ps("hi"))
        self.assertIsNotNone(res2)
        self.assertEqual(res2.matched, "hi")

    def test_repeat0(self):
        parser = p.repeat0(p.ch("a"))
        res = parser(p.ps("aaaab"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "aaaa")
        self.assertEqual(res.ast, ["a", "a", "a", "a"])

    def test_whitespace(self):
        parser = p.wsequence(p.token("hello"), p.token("world"))
        res = parser(p.ps("  hello   world"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "helloworld")

    def test_range(self):
        parser = p.range_("a", "z")
        res = parser(p.ps("m"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "m")
        self.assertIsNone(parser(p.ps("A")))

    def test_butnot(self):
        parser = p.butnot(p.token("hello"), p.token("he"))
        res = parser(p.ps("hello"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "hello")

        parser2 = p.butnot(p.token("he"), p.token("hello"))
        self.assertIsNone(parser2(p.ps("hello")))

    def test_xor(self):
        p1 = p.token("a")
        p2 = p.token("ab")
        parser = p.xor(p1, p2)
        self.assertIsNone(parser(p.ps("ab")))
        res = parser(p.ps("a"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "a")

    def test_chainl(self):
        num = p.action(p.range_("0", "9"), int)
        plus = p.token("+")

        def add(a, b):
            return a + b

        plus_op = p.action(plus, lambda _: add)
        parser = p.chainl(num, plus_op)
        res = parser(p.ps("1+2+3"))
        self.assertIsNotNone(res)
        self.assertEqual(res.ast, 6)

    def test_flatten(self):
        parser = p.flatten(
            p.sequence(p.token("a"), p.sequence(p.token("b"), p.token("c")))
        )
        res = parser(p.ps("abc"))
        self.assertIsNotNone(res)
        self.assertEqual(res.ast, ["a", "b", "c"])

    def test_negate_single(self):
        parser = p.negate(p.token("b"))
        res = parser(p.ps("a"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "a")

    def test_not_(self):
        parser = p.not_(p.token("b"))
        res = parser(p.ps("a"))
        self.assertIsNotNone(res)
        self.assertEqual(res.matched, "")


if __name__ == "__main__":
    unittest.main()
