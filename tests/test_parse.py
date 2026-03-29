import unittest
import pypeg as p


class TestPyPEG(unittest.TestCase):
    def test_basic_tokens(self):
        # Token
        parser = p.token("hello")
        res = parser(p.ps("hello world"))
        self.assertEqual(res.matched, "hello")
        self.assertEqual(res.remaining.index, 5)
        self.assertEqual(res.ast, "hello")

        # ch
        parser = p.ch("a")
        self.assertEqual(parser(p.ps("abc")).matched, "a")
        self.assertIsNone(parser(p.ps("b")))

    def test_char_factory(self):
        # Single char
        self.assertEqual(p.char("a")(p.ps("a")).matched, "a")

        # Range as function call
        parser = p.char("a", "z")
        self.assertEqual(parser(p.ps("m")).matched, "m")
        self.assertIsNone(parser(p.ps("A")))

        # Range as slice
        parser = p.char["a":"z"]
        self.assertEqual(parser(p.ps("z")).matched, "z")

        # Predefined sets
        self.assertEqual(p.char.digit(p.ps("5")).matched, "5")
        self.assertEqual(p.char.alpha(p.ps("Z")).matched, "Z")
        self.assertEqual(p.char.space(p.ps("\t")).matched, "\t")
        self.assertEqual(p.char.alnum(p.ps("a")).matched, "a")
        self.assertEqual(p.char.alnum(p.ps("5")).matched, "5")
        self.assertIsNone(p.char.alnum(p.ps("!")))

        # Any char
        self.assertEqual(p.any_char(p.ps("!")).matched, "!")

    def test_operators(self):
        # Sequence (Spirit-style >>)
        parser = p.token("abc") >> "def" >> "ghi"
        res = parser(p.ps("abcdefghi"))
        self.assertEqual(res.matched, "abcdefghi")
        self.assertEqual(res.ast, ["abc", "def", "ghi"])

        # Expectation (Spirit-style >)
        parser_exp = p.token("a") > "b"
        self.assertEqual(parser_exp(p.ps("ab")).matched, "ab")
        with self.assertRaises(p.ExpectationError):
            parser_exp(p.ps("ac"))

        # Choice (|)
        parser = p.token("hi") | "hello"
        self.assertEqual(parser(p.ps("hi")).matched, "hi")
        self.assertEqual(parser(p.ps("hello")).matched, "hello")

        # Action ([])
        parser = p.token("abc")[lambda ast: ast.upper()]
        self.assertEqual(parser(p.ps("abc")).ast, "ABC")

        # Repetition (slices)
        self.assertEqual(p.token("a")[:](p.ps("aaa")).matched, "aaa")
        self.assertEqual(p.token("a")[1:](p.ps("aaa")).matched, "aaa")
        self.assertEqual(p.token("a")[:1](p.ps("aaa")).matched, "a")
        self.assertEqual(p.token("a")[:1](p.ps("bbb")).matched, "")

        # Not (Lookahead ~)
        parser = ~p.token("no") >> p.token("yes")
        self.assertIsNotNone(parser(p.ps("yes")))
        self.assertIsNone(parser(p.ps("no")))

        # Difference (-)
        parser = p.char.alpha - "e"
        self.assertEqual(parser(p.ps("a")).matched, "a")
        self.assertIsNone(parser(p.ps("e")))

        # List with separator (%)
        parser = p.token("a") % ","
        res = parser(p.ps("a,a,a"))
        self.assertEqual(res.ast, ["a", "a", "a"])

        # Positive lookahead (+p)
        # Matches "a" followed by "b", but doesn't consume "b"
        parser_and = p.token("a") >> +p.token("b")
        res_and = parser_and(p.ps("ab"))
        self.assertEqual(res_and.matched, "a")
        self.assertEqual(res_and.remaining.index, 1)

        # XOR (^)
        parser_xor = p.token("a") ^ "b"
        self.assertEqual(parser_xor(p.ps("a")).matched, "a")
        self.assertEqual(parser_xor(p.ps("b")).matched, "b")
        self.assertIsNone((p.token("a") ^ p.char.alpha)(p.ps("a")))

    def test_fluent_methods(self):
        # .flatten()
        parser = (p.token("a") >> (p.token("b") >> p.token("c"))).flatten()
        self.assertEqual(parser(p.ps("abc")).ast, ["a", "b", "c"])

        # .join() and .flat_join()
        self.assertEqual((p.token("a") >> "b").join("-")(p.ps("ab")).ast, "a-b")
        self.assertEqual(
            (p.token("a") >> (p.token("b") >> "c")).flat_join("")(p.ps("abc")).ast,
            "abc",
        )

        # .flatmap()
        parser = (p.token("a") >> p.token("b")).flatmap(lambda x: x.upper())
        self.assertEqual(parser(p.ps("ab")).ast, ["A", "B"])

        # .semantic()
        parser = p.token("a").semantic(lambda ast: ast == "a")
        self.assertIsNotNone(parser(p.ps("a")))
        parser_fail = p.token("a").semantic(lambda ast: ast == "b")
        self.assertIsNone(parser_fail(p.ps("a")))

        # .maybe(), .star(), .plus()
        self.assertEqual(p.token("a").maybe()(p.ps("b")).matched, "")
        self.assertEqual(p.token("a").star()(p.ps("aaa")).matched, "aaa")
        self.assertEqual(p.token("a").plus()(p.ps("aaa")).matched, "aaa")

        # .expect()
        self.assertEqual((p.token("a").expect() >> "b")(p.ps("ab")).ast, ["b"])

        # .if_error()
        error_called = False

        def on_error():
            nonlocal error_called
            error_called = True

        p.token("a").if_error(on_error)(p.ps("b"))
        self.assertTrue(error_called)

    def test_whitespace_handling(self):
        # wsequence
        parser = p.wsequence("hello", "world")
        res = parser(p.ps("  hello   world"))
        self.assertEqual(res.matched, "helloworld")
        self.assertEqual(res.ast, ["hello", "world"])

        # wlist
        parser_wl = p.wlist(p.char.digit, ",")
        self.assertEqual(parser_wl(p.ps(" 1 , 2 ")).ast, ["1", "2"])

    def test_negate_and_special(self):
        # negate
        self.assertEqual(p.negate(p.token("b"))(p.ps("a")).matched, "a")

        # end_p, nothing_p, epsilon_p
        self.assertIsNotNone(p.end_p(p.ps("")))
        self.assertIsNone(p.nothing_p(p.ps("a")))
        self.assertEqual(p.epsilon_p(p.ps("a")).matched, "")

    def test_complex_structures(self):
        # left_factor
        ast = ["a", ["b", "c"]]
        self.assertEqual(p.left_factor(ast), [["a", "b"], "c"])

        # butnot
        self.assertEqual(
            p.butnot(p.token("abc"), p.token("ab"))(p.ps("abc")).matched, "abc"
        )
        self.assertIsNone(p.butnot(p.token("a"), p.token("ab"))(p.ps("ab")))

    def test_internals(self):
        # Result repr
        res = p.Result("rem", "match", "ast")
        self.assertIn("match", repr(res))

        # ExpectationError
        err = p.ExpectationError(p.ps("abc", 1), "xyz")
        self.assertEqual(str(err), "Expected xyz at index 1")

        # ParseState methods
        state = p.ps("hello")
        self.assertEqual(state.substring(0, 5), "hello")
        self.assertEqual(state.at(0), "h")
        self.assertEqual(len(state), 5)


if __name__ == "__main__":
    unittest.main()
