"""The AI answers the member who asked, also in a busy channel."""
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fakes import bot_user, sent_text
from fakes import message as fake_message
from garlicbot import ai, chat, support, wiki

OTHER = SimpleNamespace(bot=False, id=302830866886033418, display_name="Other")
SARC = "Can I send just the SARC save to my PS5 with GarlicTransfer? <@302830866886033418> " + "My upload stopped. " * 25


def busy_channel(count=100, text=SARC):
    async def history(**_):
        for number in range(count):
            yield SimpleNamespace(id=number, content=f"{number}: {text}", author=OTHER, embeds=[], components=[], mentions=[],
                                  created_at=datetime.now(timezone.utc))
    return history


class RightQuestionTests(unittest.IsolatedAsyncioTestCase):
    async def ask(self, question, answers=("Hey! What do you need?",), reference=None, **history):
        message = fake_message(question, user=bot_user(), reference=reference)
        message.id = id(message)
        message.channel.history = busy_channel(**history)
        asked = AsyncMock(side_effect=list(answers))
        with patch.object(ai, "ask", asked), patch.object(wiki, "refresh", AsyncMock()), \
                patch.object(chat, "claim_ai_message", return_value=True), patch.object(chat, "already_replied", AsyncMock(return_value=False)), \
                patch.object(chat.log, "warning"):
            await chat.reply(message, question, bot_user())
        return message, asked

    async def test_the_question_is_never_cut_off(self):
        for text in ("I'm a subscriber but my account shows I'm not.", "Change the topic", "did anyone have this too?", "é" * 1900, "x" * 4000):
            for history in ({}, {"text": "日本語のメッセージ" * 60}):
                _, asked = await self.ask(text, **history)
                prompt = asked.await_args.args[0]
                for provider, limit in ai.RELAY_PROMPT.items():
                    sent = ai._shorten(prompt, limit)
                    self.assertLessEqual(len(sent.encode()), limit)
                    self.assertIn(f"test (<@111>): {text}", sent, provider)
                    self.assertIn("Answer only the message above", sent)
                    self.assertTrue(sent.startswith("You are garlicbot"))

    async def test_the_newest_messages_are_kept(self):
        _, asked = await self.ask("my upload fails")
        prompt = asked.await_args.args[0]
        self.assertIn("Other: 0: Can I", prompt)  # the newest one comes first from Discord
        self.assertNotIn("Other: 99: Can I", prompt)
        self.assertLess(prompt.index("(end of the history)"), prompt.index("my upload fails"))

    async def test_nobody_else_can_be_mentioned(self):
        _, asked = await self.ask("my upload fails")
        self.assertNotIn(str(OTHER.id), asked.await_args.args[0])
        wrong = SimpleNamespace(author=SimpleNamespace(id=bot_user().id, bot=True, display_name="garlicbot"), embeds=[], components=[],
                                attachments=[], content=f"<@{OTHER.id}> Yes, you can send just the SARC slot.")
        _, asked = await self.ask("What?", reference=SimpleNamespace(resolved=wrong, message_id=5))  # a reply to a wrong answer
        self.assertIn("just the SARC slot", asked.await_args.args[0])
        self.assertNotIn(str(OTHER.id), asked.await_args.args[0])
        with patch.object(chat, "is_staff", return_value=True):
            _, asked = await self.ask("my upload fails")
        self.assertIn(f"Other (<@{OTHER.id}>)", asked.await_args.args[0])

    async def test_an_answer_for_somebody_else_is_not_sent(self):
        wrong = f"<@{OTHER.id}> Yes, but **not as a loose file**."
        message, asked = await self.ask("I am a subscriber", answers=(wrong, "Check your account."))
        self.assertEqual(asked.await_count, 2)
        self.assertNotIn("Can I send just the SARC", asked.await_args.args[0])  # without the history
        self.assertIn("Check your account.", sent_text(message.reply))
        message, _ = await self.ask("I am a subscriber", answers=(wrong, wrong))
        self.assertNotIn("loose file", sent_text(message.reply))
        for answer, other in ((wrong, True), (f"<@{OTHER.id}>, do this", True), (f"**<@{OTHER.id}>** Yes", True),
                              (f"<@{OTHER.id}> did.", False), ("<@111111111111111111> Yes", False), ("Yes", False)):
            self.assertEqual(chat._for_somebody_else(answer, [SimpleNamespace(id=111111111111111111)]), other, answer)

    async def test_the_relay_gets_the_end_of_a_long_prompt(self):
        reader = AsyncMock()
        reader.readline.return_value = b'{"answer":"ok"}\n'
        writer = Mock(drain=AsyncMock())
        with patch.object(Path, "read_text", return_value="test"), patch("asyncio.open_connection", AsyncMock(return_value=(reader, writer))):
            for provider in ("claude", "kimi"):
                await ai.relay_call(provider, "START " + "history " * 9000 + "THE QUESTION", "")
                prompt = json.loads(writer.write.call_args.args[0])["prompt"]
                self.assertTrue(prompt.startswith("START") and prompt.endswith("THE QUESTION"))
                self.assertLessEqual(len(prompt), ai.RELAY_PROMPT[provider])

    def test_a_hello_without_a_question(self):
        for text in ("hello i need some help", "Hi, I need help please!", "help", "help me", "can you help me?", "hey", "I’m looking for help"):
            self.assertEqual(support.vague_help(text), text != "hey", text)
        for text in ("i need help with my save", "help my ps5 is not found", "can you help @tyson", "how do I get help with CE-107113-3", ""):
            self.assertFalse(support.vague_help(text), text)


if __name__ == "__main__":
    unittest.main()
