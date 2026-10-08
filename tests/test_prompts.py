"""
Unit tests for core.prompts, the single place the pipeline reads a typed
answer: the /b and /q commands, the plain-word shortcuts (numbered menus
only), the permanent hint line, and closed input.

Run with:
    python -m unittest tests.test_prompts -v
"""

import string
import unittest
from unittest import mock

from core import prompts
from core.logging_setup import PipelineError
from core.names import ask_valid_name, check_directory_name
from tests._scripted import typed

OPTIONS = [("a", "Alpha"), ("b", "Beta"), ("c", "Gamma")]
HINT = "/b back      /q quit"
COMMANDS = ("/b", "/back", "/q", "/quit")


class CommandsCannotCollideTests(unittest.TestCase):
    def test_a_name_can_never_contain_a_slash(self):
        for ch in string.printable:
            problem = check_directory_name("a" + ch)
            allowed = ch.isascii() and (ch.isalnum() or ch in "_-")
            self.assertEqual(problem is None, allowed, repr(ch))
        self.assertIsNotNone(check_directory_name("a/b"))

    def test_no_command_is_a_valid_name(self):
        for command in COMMANDS:
            self.assertIsNotNone(check_directory_name(command), command)

    def test_no_command_is_a_number_or_a_menu_choice(self):
        for command in COMMANDS:
            self.assertFalse(command.isdigit())
            with self.assertRaises(ValueError):
                float(command)
            self.assertNotIn(command, prompts.MENU_BACK_WORDS + prompts.MENU_QUIT_WORDS)
        self.assertEqual({c[0] for c in COMMANDS}, {"/"})

    def test_plain_words_are_valid_names(self):
        for word in ("q", "quit", "QUIT", "b", "back", "exit"):
            self.assertIsNone(check_directory_name(word), word)

    def test_command_matching_ignores_case_and_spaces(self):
        for raw, expected in (("/B", "back"), ("  /Back ", "back"), ("/Q", "quit"),
                              (" /QUIT", "quit"), ("b", None), ("q", None), ("", None)):
            self.assertEqual(prompts.command_of(raw), expected, raw)


class MenuChooserTests(unittest.TestCase):
    def test_number_returns_the_key(self):
        with typed("2"):
            self.assertEqual(prompts.choose("Pick", OPTIONS), "b")

    def test_slash_b_and_plain_back_words_and_enter_go_back(self):
        for answer in ("/b", "/BACK", " /b ", "b", "back", "BACK", ""):
            with typed(answer):
                self.assertIsNone(prompts.choose("Pick", OPTIONS), repr(answer))

    def test_slash_q_and_plain_quit_words_leave_the_program_with_code_0(self):
        for answer in ("/q", "/QUIT", "q", "quit", "exit", "Q"):
            with typed(answer):
                with self.assertRaises(SystemExit) as caught:
                    prompts.choose("Pick", OPTIONS)
                self.assertEqual(caught.exception.code, 0, answer)

    def test_invalid_answer_reprompts(self):
        with typed("9", "x", "3") as (scripted, out):
            self.assertEqual(prompts.choose("Pick", OPTIONS), "c")
        self.assertEqual(len(scripted.prompts), 3)
        self.assertIn("Enter 1 to 3", out.getvalue())

    def test_inside_a_chain_back_and_quit_are_exceptions(self):
        with typed("/b"):
            with self.assertRaises(prompts.GoBack):
                prompts.choose("Pick", OPTIONS, chain=True)
        with typed("/q"):
            with self.assertRaises(prompts.ChainCancelled):
                prompts.choose("Pick", OPTIONS, chain=True)

    def test_closed_input_leaves_the_program(self):
        with typed():
            with self.assertRaises(SystemExit) as caught:
                prompts.choose("Pick", OPTIONS)
        self.assertEqual(caught.exception.code, 0)


class ChooserWithDefaultTests(unittest.TestCase):
    def test_enter_takes_the_default(self):
        with typed(""):
            self.assertEqual(prompts.choose_with_default("Pick", OPTIONS, 2), "b")

    def test_number_returns_key(self):
        with typed("3"):
            self.assertEqual(prompts.choose_with_default("Pick", OPTIONS, 1), "c")

    def test_back_commands_and_words_raise_goback(self):
        for answer in ("/b", "/back", "b", "back"):
            with typed(answer):
                with self.assertRaises(prompts.GoBack):
                    prompts.choose_with_default("Pick", OPTIONS)

    def test_quit_commands_and_words_cancel_the_chain(self):
        for answer in ("/q", "/quit", "q", "quit", "exit"):
            with typed(answer):
                with self.assertRaises(prompts.ChainCancelled):
                    prompts.choose_with_default("Pick", OPTIONS)

    def test_invalid_reprompts_with_default_wording(self):
        with typed("zz", "") as (_, out):
            prompts.choose_with_default("Pick", OPTIONS)
        self.assertIn("press Enter for the default", out.getvalue())


class FreeAnswerPromptsHaveNoShortcutsTests(unittest.TestCase):
    PLAIN = ("b", "back", "q", "quit", "exit", "QUIT")

    def test_text_prompt_returns_plain_words_as_text(self):
        for word in self.PLAIN:
            with typed(word):
                self.assertEqual(prompts.ask_text("Name"), word)

    def test_text_prompt_commands(self):
        with typed("/b"), self.assertRaises(prompts.GoBack):
            prompts.ask_text("Name")
        with typed("/q"), self.assertRaises(prompts.ChainCancelled):
            prompts.ask_text("Name")

    def test_text_prompt_enter_takes_default(self):
        with typed(""):
            self.assertEqual(prompts.ask_text("Name", "dflt"), "dflt")

    def test_number_prompt_treats_plain_words_as_bad_numbers(self):
        for word in ("b", "q", "quit", "back", "exit"):
            with typed(word, "7") as (scripted, out):
                self.assertEqual(prompts.ask_number("Value"), 7.0)
            self.assertEqual(len(scripted.prompts), 2, word)
            self.assertIn("not a number", out.getvalue())

    def test_number_prompt_commands(self):
        with typed("/b"), self.assertRaises(prompts.GoBack):
            prompts.ask_number("Value")
        with typed("/QUIT"), self.assertRaises(prompts.ChainCancelled):
            prompts.ask_number("Value")

    def test_number_prompt_rules(self):
        with typed("0", "-1", "2.5") as (_, out):
            self.assertEqual(prompts.ask_number("V", allow_negative=False), 2.5)
        self.assertEqual(out.getvalue().count("greater than zero"), 2)
        with typed("1.5", "3") as (_, out):
            self.assertEqual(prompts.ask_number("V", integer=True), 3)
        with typed("") as _:
            self.assertEqual(prompts.ask_number("V", default=4), 4.0)

    def test_yes_no_prompt_treats_plain_words_as_invalid(self):
        for word in ("b", "q", "quit", "back"):
            with typed(word, "y") as (scripted, _):
                self.assertTrue(prompts.ask_yes_no("Sure?"))
            self.assertEqual(len(scripted.prompts), 2, word)

    def test_yes_no_prompt_values_and_commands(self):
        for answer, expected in (("y", True), ("YES", True), ("n", False), ("no", False)):
            with typed(answer):
                self.assertEqual(prompts.ask_yes_no("Sure?"), expected)
        with typed(""):
            self.assertFalse(prompts.ask_yes_no("Sure?"))
        with typed(""):
            self.assertTrue(prompts.ask_yes_no("Sure?", default=True))
        with typed("/b"), self.assertRaises(prompts.GoBack):
            prompts.ask_yes_no("Sure?")
        with typed("/q"), self.assertRaises(prompts.ChainCancelled):
            prompts.ask_yes_no("Sure?")


class NamePromptTests(unittest.TestCase):
    def ask(self):
        from tagging.setup_run import ask_text
        return ask_valid_name(ask_text, "Name for this run", default="run_01")

    def test_plain_words_are_accepted_as_names(self):
        for word in ("q", "quit", "QUIT", "b", "back", "exit"):
            with typed(word):
                self.assertEqual(self.ask(), word)

    def test_commands_leave_the_name_prompt_and_are_never_a_name(self):
        for command, exc in (("/b", prompts.GoBack), ("/back", prompts.GoBack),
                             ("/q", prompts.ChainCancelled), ("/quit", prompts.ChainCancelled)):
            with typed(command):
                with self.assertRaises(exc):
                    self.ask()


class HintLineTests(unittest.TestCase):
    """G2: every prompt the module serves shows the permanent hint line, on
    every appearance (also after an invalid answer)."""

    def shown(self, call, *answers):
        with typed(*answers) as (_, out):
            call()
        return out.getvalue()

    def test_menu_chooser(self):
        text = self.shown(lambda: prompts.choose("Pick", OPTIONS), "x", "1")
        self.assertEqual(text.count(HINT), 1)          # once per screen
        self.assertNotIn("b. back", text)
        self.assertNotIn("q. quit", text)

    def test_chooser_with_default(self):
        self.assertIn(HINT, self.shown(lambda: prompts.choose_with_default("Pick", OPTIONS), ""))

    def test_text_number_yes_no_print_it_before_every_read(self):
        text = self.shown(lambda: prompts.ask_text("Name"), "x")
        self.assertEqual(text.count(HINT), 1)
        text = self.shown(lambda: prompts.ask_number("N"), "a", "b", "1")
        self.assertEqual(text.count(HINT), 3)
        text = self.shown(lambda: prompts.ask_yes_no("Sure?"), "perhaps", "y")
        self.assertEqual(text.count(HINT), 2)

    def test_main_menu_shows_only_quit(self):
        text = self.shown(lambda: prompts.choose("Which project?", OPTIONS, show_back=False), "1")
        self.assertIn("/q quit", text)
        self.assertNotIn("/b", text)

    def test_plain_word_shortcut_is_not_advertised(self):
        text = self.shown(lambda: prompts.choose("Pick", OPTIONS), "1")
        for advertised in ("b. ", "q. ", " exit", "quit,", "back,"):
            self.assertNotIn(advertised, text)


class ClosedInputTests(unittest.TestCase):
    def test_every_prompt_type_leaves_the_program_on_end_of_input(self):
        calls = (
            lambda: prompts.choose("P", OPTIONS),
            lambda: prompts.choose_with_default("P", OPTIONS),
            lambda: prompts.ask_text("T"),
            lambda: prompts.ask_number("N"),
            lambda: prompts.ask_yes_no("Y"),
        )
        for call in calls:
            with typed():
                with self.assertRaises(SystemExit):
                    call()

    def test_keyboard_interrupt_leaves_the_program(self):
        with mock.patch("builtins.input", side_effect=KeyboardInterrupt), \
                mock.patch("sys.stdout"):
            with self.assertRaises(SystemExit) as caught:
                prompts.ask_number("N")
        self.assertEqual(caught.exception.code, 0)


class ChainRunnerTests(unittest.TestCase):
    def make_steps(self, log):
        def step(key):
            def run(state):
                answer = prompts.ask_text(key, default=state.get(key, ""))
                log.append((key, answer))
                state[key] = answer
            return run
        return [step("one"), step("two"), step("three")]

    def test_back_returns_to_previous_question_with_earlier_answer_as_default(self):
        log = []
        with typed("a", "b1", "/b", "", "c") as (scripted, _):
            state = prompts.run_chain(self.make_steps(log))
        self.assertEqual(state, {"one": "a", "two": "b1", "three": "c"})
        # After /b at question three, question two is asked again with its
        # earlier answer b1 shown as the default.
        self.assertIn("[b1]", scripted.prompts[3])

    def test_back_at_the_first_question_cancels(self):
        with typed("/b"), self.assertRaises(prompts.ChainCancelled):
            prompts.run_chain(self.make_steps([]))

    def test_quit_cancels_from_any_depth(self):
        with typed("a", "b", "/q"), self.assertRaises(prompts.ChainCancelled):
            prompts.run_chain(self.make_steps([]))

    def test_skipped_steps_are_passed_over_when_stepping_back(self):
        order = []

        def first(state):
            order.append("first")
            state["x"] = prompts.ask_text("first")

        def skipped(state):
            order.append("skipped")
            return prompts.SKIP

        def last(state):
            order.append("last")
            state["y"] = prompts.ask_text("last")

        with typed("a", "/b", "a2", "z"):
            state = prompts.run_chain([first, skipped, last])
        self.assertEqual(state, {"x": "a2", "y": "z"})


class CancelledGuardTests(unittest.TestCase):
    def test_commands_escaping_an_action_are_a_normal_return(self):
        def action():
            raise prompts.ChainCancelled()

        with typed() as (_, out):
            self.assertIsNone(prompts.cancelled_guard(action, "Stopped."))
        self.assertIn("Stopped.", out.getvalue())

    def test_other_errors_still_propagate(self):
        def action():
            raise PipelineError("real")

        with self.assertRaises(PipelineError):
            prompts.cancelled_guard(action)


if __name__ == "__main__":
    unittest.main()
