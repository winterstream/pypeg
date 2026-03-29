#  Copyright (C) 2007 Chris Double.
#                2008 Wynand Winterbach - ported from Javascript to Python
#                2026 Wynand Winterbach - ported to Python 3 and added tests
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice,
#     this list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  THIS SOFTWARE IS PROVIDED ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES,
#  INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
#  FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
#  DEVELOPERS AND CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
#  SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
#  PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
#  OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
#  WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
#  OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
#  ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from collections import defaultdict
from functools import reduce


class ParseState:
    __slots__ = ["input", "index", "cache"]
    parser_id = 0

    def __init__(self, input, index=None, cache=None):
        self.input = input
        self.index = index or 0
        self.cache = cache if cache else defaultdict(lambda: defaultdict(lambda: None))

    def from_p(self, index):
        return ParseState(self.input, self.index + index, self.cache)

    def substring(self, start, end):
        return self.input[start + self.index : end + self.index]

    def at(self, index):
        return self.input[self.index + index]

    def __repr__(self):
        return "ParseState(%s)" % self.input[self.index :]

    def get_cached(self, pid):
        return self.cache[pid][self.index]

    def put_cached(self, pid, val):
        self.cache[pid][self.index] = val
        return val

    def __len__(self):
        return len(self.input) - self.index

    @classmethod
    def get_pid(cls):
        cls.parser_id += 1
        return cls.parser_id


ps = ParseState


class Result:
    __slots__ = ["remaining", "matched", "ast"]

    def __init__(self, remaining, matched, ast):
        self.remaining = remaining
        self.matched = matched
        self.ast = ast

    def __repr__(self):
        return repr(
            {"remaining": self.remaining, "matched": self.matched, "ast": self.ast}
        )


class ExpectationError(Exception):
    def __init__(self, state, expected):
        self.state = state
        self.expected = expected
        super().__init__(f"Expected {expected} at index {state.index}")


class Parser:
    def __init__(self, f):
        self.f = f
        self.__name__ = getattr(f, "__name__", "parser")

    def __call__(self, state):
        return self.f(state)

    def __rshift__(self, other):
        return sequence(self, as_parser(other))

    def __rrshift__(self, other):
        return sequence(as_parser(other), self)

    def __gt__(self, other):
        return expectation(self, as_parser(other))

    def __or__(self, other):
        return choice(self, as_parser(other))

    def __ror__(self, other):
        return choice(as_parser(other), self)

    def __getitem__(self, other):
        if callable(other):
            return action(self, other)
        if isinstance(other, slice):
            if other.stop == 1:
                return optional(self)
            if other.start == 1:
                return repeat1(self)
            return repeat0(self)
        raise TypeError("Parser[] expects a callable or a slice")

    def __invert__(self):
        return not_(self)

    def __pos__(self):
        return and_(self)

    def __sub__(self, other):
        return difference(self, as_parser(other))

    def __mod__(self, other):
        return list_(self, as_parser(other))

    def __xor__(self, other):
        return xor(self, as_parser(other))

    def __rxor__(self, other):
        return xor(as_parser(other), self)

    def maybe(self):
        return optional(self)

    def star(self):
        return repeat0(self)

    def plus(self):
        return repeat1(self)

    def flatten(self):
        return flatten(self)

    def flat_join(self, sep=""):
        return join_action(flatten(self), sep)

    def join(self, sep):
        return join_action(self, sep)

    def flatmap(self, f):
        return action(self, lambda ast: flatmap(f, ast))

    def semantic(self, f):
        return semantic(self, f)

    def expect(self):
        return expect(self)

    def whitespace(self):
        return whitespace(self)

    def if_error(self, f):
        return if_error(self, f)


def cacheable(f):
    def memoized_f(*args):
        pid = ParseState.get_pid()
        p = f(*args)

        def exec_and_memoize(state):
            cached = state.get_cached(pid)
            return cached if cached else state.put_cached(pid, p(state))

        exec_and_memoize.__name__ = f.__name__
        # Transfer metadata if present (e.g. for sequence flattening)
        if hasattr(p, "_is_sequence"):
            exec_and_memoize._is_sequence = True
            exec_and_memoize._parsers = p._parsers

        return Parser(exec_and_memoize)

    return memoized_f


def as_parser(p):
    return Parser(token(str(p))) if isinstance(p, str) else p


def convert_str_to_parser(f):
    def converted_f(*args):
        return f(*(as_parser(arg) for arg in args))

    return converted_f


@cacheable
@convert_str_to_parser
def expectation(p1, p2):
    def parser(state):
        res1 = p1(state)
        if not res1:
            return None
        res2 = p2(res1.remaining)
        if not res2:
            raise ExpectationError(res1.remaining, p2.__name__)

        ast = []
        if res1.ast is not None:
            ast.append(res1.ast)
        if res2.ast is not None:
            ast.append(res2.ast)

        return Result(res2.remaining, res1.matched + res2.matched, ast)

    p_obj = Parser(parser)
    return p_obj


@cacheable
def token(s):
    def parser(state):
        if len(state) >= len(s) and state.substring(0, len(s)) == s:
            return Result(state.from_p(len(s)), s, s)
        else:
            return None

    return parser


@cacheable
def ch(c):
    def parser(state):
        if len(state) >= 1 and state.at(0) == c:
            return Result(state.from_p(1), c, c)
        else:
            return None

    return parser


@cacheable
def range_(lower, upper):
    def parser(state):
        if len(state) < 1:
            return None
        else:
            ch = state.at(0)
            if lower <= ch <= upper:
                return Result(state.from_p(1), ch, ch)
            else:
                return None

    return parser


@cacheable
def _any_char_factory():
    def parser(state):
        if len(state) >= 1:
            c = state.at(0)
            return Result(state.from_p(1), c, c)
        return None

    return parser


any_char = _any_char_factory()


class CharFactory:
    def __call__(self, lower=None, upper=None):
        if lower is None:
            return any_char
        if upper is None:
            return ch(lower)
        return range_(lower, upper)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return range_(key.start, key.stop)
        return ch(key)

    @property
    def digit(self):
        return range_("0", "9")

    @property
    def alpha(self):
        return range_("a", "z") | range_("A", "Z")

    @property
    def alnum(self):
        return self.alpha | self.digit

    @property
    def space(self):
        return choice(*(ch(c) for c in " \t\n\r"))


char = CharFactory()


@cacheable
@convert_str_to_parser
def action(p, f):
    def parser(state):
        x = p(state)
        if x:
            x.ast = f(x.ast)
            return x
        else:
            return None

    return parser


def join_action(p, sep):
    return action(as_parser(p), lambda ast: sep.join(ast))


def left_factor(ast):
    return reduce(lambda v, action: [v, action], ast[1], ast[0])


@convert_str_to_parser
def left_factor_action(p):
    return action(p, left_factor)


@cacheable
@convert_str_to_parser
def negate(p):
    def parser(state):
        if len(state) >= 1:
            if not p(state):
                return Result(state.from_p(1), state.at(0), state.at(0))
            else:
                return None
        else:
            return None

    return parser


def _end_p(state):
    if len(state) == 0:
        return Result(state, None, None)
    else:
        return None


end_p = Parser(_end_p)


def _nothing_p(state):
    return None


nothing_p = Parser(_nothing_p)


@cacheable
@convert_str_to_parser
def sequence(*parsers):
    # Flatten nested sequence parsers to keep AST flat
    flat_parsers = []
    for p in parsers:
        if hasattr(p.f, "_is_sequence"):
            flat_parsers.extend(p.f._parsers)
        else:
            flat_parsers.append(p)

    def parser(state):
        ast = []
        matched = []

        for p in flat_parsers:
            result = p(state)
            if result is not None:
                if result.ast is not None:
                    ast.append(result.ast)
                if result.matched is not None:
                    matched.append(result.matched)
            else:
                return None
            state = result.remaining
        return Result(state, "".join(matched), ast)

    parser._is_sequence = True
    parser._parsers = flat_parsers
    return parser


@cacheable
@convert_str_to_parser
def choice(*parsers):
    def parser(state):
        for result in (p(state) for p in parsers):
            if result:
                return result
        return None

    return parser


def repeat_loop(p, state, result):
    ast = []
    matched = []

    while result:
        if result.ast != None:
            ast.append(result.ast)
            matched.append(result.matched)
        if result.remaining.index == state.index:
            break
        state = result.remaining
        result = p(state)
    return Result(state, "".join(matched), ast)


@cacheable
@convert_str_to_parser
def repeat0(p):
    def parser(state):
        return repeat_loop(p, state, p(state))

    return parser


@cacheable
@convert_str_to_parser
def repeat1(p):
    def parser(state):
        result = p(state)
        if not result:
            return None
        else:
            return repeat_loop(p, state, result)

    return parser


@convert_str_to_parser
def expect(p):
    return action(p, lambda ast: None)


whitespace_p = repeat0(choice(*(expect(ch(c)) for c in "\t\n\r ")))


@convert_str_to_parser
def whitespace(p):
    def parser(state):
        return p(whitespace_p(state).remaining)

    return Parser(parser)


@cacheable
@convert_str_to_parser
def wsequence(*parsers):
    return sequence(*(whitespace(p) for p in parsers))


@cacheable
@convert_str_to_parser
def butnot(p1, p2):
    def parser(state):
        ar, br = p1(state), p2(state)
        if not br:
            return ar
        else:
            if ar and (len(ar.matched) > len(br.matched)):
                return ar
            else:
                return None

    return parser


@cacheable
@convert_str_to_parser
def difference(p1, p2):
    def parser(state):
        ar = p1(state)
        if not ar:
            return None
        br = p2(state)
        if not br:
            return ar
        if len(br.matched) >= len(ar.matched):
            return None
        return ar

    return parser


@cacheable
@convert_str_to_parser
def xor(p1, p2):
    def parser(state):
        ar, br = p1(state), p2(state)
        if ar is not None and br is not None:
            return None
        else:
            return ar or br

    return parser


@cacheable
@convert_str_to_parser
def optional(p):
    def parser(state):
        return p(state) or Result(state, "", None)

    return parser


@convert_str_to_parser
def chain(p, s, f):
    return action(
        sequence(p, repeat0(action(sequence(s, p), f))), lambda ast: [ast[0]] + ast[1]
    )


@convert_str_to_parser
def chainl(p, s):
    return action(
        sequence(p, repeat0(sequence(s, p))),
        lambda ast: reduce(lambda v, action: action[0](v, action[1]), ast[1], ast[0]),
    )


@convert_str_to_parser
def list_(p, s):
    return chain(p, s, lambda ast: ast[1])


def if_error(p, f):
    def parser(state):
        result = p(state)
        if not result:
            f()
        return result

    return Parser(parser)


@convert_str_to_parser
def wlist(*parsers):
    return list_(*(whitespace(p) for p in parsers))


def _epsilon_p(state):
    return Result(state, "", None)


epsilon_p = Parser(_epsilon_p)


def semantic(p, f):
    def parser(state):
        res = p(state)
        if res and f(res.ast):
            return res
        return None

    return Parser(parser)


@cacheable
@convert_str_to_parser
def and_(p):
    def parser(state):
        return Result(state, "", None) if p(state) else None

    return parser


@cacheable
@convert_str_to_parser
def not_(p):
    def parser(state):
        return None if p(state) else Result(state, "", None)

    return parser


def flatmap(f, seq):
    work_stack = [iter(seq)]
    result = []

    while len(work_stack) > 0:
        try:
            item = next(work_stack[-1])
            if isinstance(item, (list, tuple)):
                work_stack.append(iter(item))
            else:
                result.append(f(item))
        except StopIteration:
            work_stack.pop()
    return result


def flatten(p):
    return action(p, lambda ast: flatmap(lambda x: x, ast))


def flat_join(p):
    return join_action(flatten(p), "")
