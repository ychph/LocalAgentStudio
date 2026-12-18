import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentproject.config import Settings
from agentproject.runtime.agent import MAX_ACTIONS, agent, parse_decision, user_evidence


def decision(kind, **kwargs):
    return json.dumps({"kind": kind, **kwargs})


def run(source, **kwargs):
    return decision("ACT", tool="run_python", filename="test.py", source=source, **kwargs)


def plan(*steps):
    return json.dumps({"steps": list(steps)})


def ok(stdout="42"):
    return {"status": "ok", "stdout": stdout, "exit_code": 0, "path": "test.py"}


class UnifiedAgentTests(IsolatedAsyncioTestCase):
    async def test_chengdu_log_action_repair_reuses_query_without_dispatching_invalid_plan(self):
        url = "https://example.org/weather"
        result, model, tools = await self.invoke([
            decision("PLAN", tool="search_web", query="成都今天天气", limit=3),
            decision("ACT", tool="search_web", filename="", source=""),
            decision("ANSWER", answer="找到了天气来源，尚未核实正文。", task_status="partial"),
        ], [{"status":"ok", "links":[url], "results":[
            {"url":url, "title":"成都天气预报", "summary":"本地气象台发布的市区天气。"}],
        }], query="去查查成都的")
        tools.assert_awaited_once()
        self.assertEqual(tools.await_args.args[0].query, "成都今天天气")
        self.assertIn("已保留搜索关键词", model.await_args_list[1].args[0][1]["content"])
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("read_web", result["answer"])

    async def test_chengdu_plan_rejects_tourism_then_accepts_refined_search(self):
        url = "https://example.org/chengdu"
        irrelevant = {"status":"ok", "links":[url], "results":[
            {"url":url, "title":"成都市百科", "summary":"四川省辖地级市，成都是省会。"},
            {"url":url+"/travel", "title":"成都旅游攻略", "summary":"秋高气爽，推荐景点和美食。"}]}
        relevant = {"status":"ok", "links":[url], "results":[
            {"url":url, "title":"成都天气预报", "summary":"公开气象资料。"}]}
        result, _, _ = await self.invoke([
            decision("PLAN", reason="查询天气"),
            plan({"objective":"搜索成都实时天气", "tool":"search_web", "target":"成都天气"}),
            decision("ACT", tool="search_web", query="成都今天实时天气"),
            decision("ANSWER", answer="成都旅游攻略", task_status="completed"),
            decision("ACT", tool="search_web", query="成都 气象台 天气预报"),
            decision("ACT", tool="read_web", url=url),
            decision("ANSWER", answer="查到模拟气象正文。"),
        ], [irrelevant, relevant, {"status":"ok", "url":url, "stdout":"成都天气：示例中的气象台发布了预报。"}],
            query="去查查成都的")
        self.assertEqual([r["status"] for r in result["tool_runs"]], ["ok", "ok", "ok"])
        self.assertEqual([r["step_completed"] for r in result["tool_runs"][:2]], [False, True])
        self.assertEqual(result["completed_steps"], 1)
        self.assertEqual(result["goal_status"], "evidence_available")
        self.assertNotIn("成都旅游攻略", result["answer"])

    async def test_search_topic_is_not_a_url_and_irrelevant_body_cannot_close(self):
        url = "https://example.org/reference"
        result, _, _ = await self.invoke([
            decision("PLAN", reason="搜索文档"),
            plan({"objective":"找文档", "tool":"search_web", "target":"SQLite transaction"}),
            decision("ACT", tool="search_web", query="SQLite transaction reference"),
            decision("ACT", tool="read_web", url=url),
            decision("ANSWER", answer="没有核实到文档。", task_status="partial"),
        ], [{"status":"ok", "links":[url], "results":[
            {"url":url, "title":"Tourist information", "summary":"Restaurants downtown"}]},
            {"status":"ok", "url":url, "stdout":"Tourist information and restaurants"}],
            query="联网搜索 SQLite transaction 文档并核实。")
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertTrue(all(not row["evidence"] for row in result["tool_runs"]))

    def test_missing_act_query_reports_specific_error(self):
        with self.assertRaisesRegex(ValueError, "ACT search_web.*query"):
            parse_decision(decision("ACT", tool="search_web"))

    async def test_links_do_not_close_research_but_can_close_link_request(self):
        url = "https://example.org/reference"
        links = {"status": "ok", "links": [url], "stdout": url}
        result, model, tools = await self.invoke([
            decision("ACT", tool="search_web", query="reference"),
            decision("ACT", tool="read_web", url=url),
            decision("ANSWER", answer="根据正文，这是参考文档。"),
        ], [links, {"status": "ok", "url": url, "stdout": "Reference body"}],
            query="联网搜索并核实参考说明。")
        self.assertEqual(result["outcome"], "completed")
        self.assertIn("ACT", model.await_args_list[1].kwargs["schema"]["properties"]["kind"]["enum"])
        self.assertEqual(tools.await_count, 2)
        result, _, tools = await self.invoke([
            decision("ACT", tool="search_web", query="reference"),
            decision("ANSWER", answer=url),
        ], [links], query="联网搜索，列出相关链接。不需要核实正文。")
        self.assertEqual(result["outcome"], "completed")
        tools.assert_awaited_once()

    async def test_successful_read_of_other_file_does_not_complete_target(self):
        result, _, _ = await self.invoke([
            decision("ACT", tool="read_file", path="docs/other.md"),
            decision("ANSWER", answer="其他文件无效，未确认所需内容。", task_status="failed"),
        ], [{"status": "ok", "path": "docs/other.md", "stdout": "1: other"}],
            query="读取 docs/target.md，但不要读取 docs/private.md。")
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("缺少成功回执：read_file", result["answer"])

    async def test_pasted_cmd_is_data_and_suggests_web_only_without_tools(self):
        query = ('以下是一个 cmd 文件。我现在只需要启动网页的服务器端口那部分，请你给我分开。\n\n'
                 '@echo off\necho Read README.md\n'
                 '".venv\\Scripts\\python.exe" -X utf8 scripts\\start_studio.py %*')
        self.assertEqual(user_evidence(query), (set(), False))
        result, model, tools = await self.invoke([
            decision("PLAN", reason="wrong route", required_tools=["read_file", "apply_patch"]),
            decision("ANSWER", answer="使用 python -m uvicorn agentproject.main:app --port 8013。",
                     required_tools=["read_file"]),
        ], query=query)
        self.assertEqual(result["goal_status"], "chat")
        self.assertIn("agentproject.main:app", result["answer"])
        self.assertNotIn("8013", str(model.call_args.args[0]))
        tools.assert_not_called()
        self.assertEqual(user_evidence("请直接修改 start-studio.cmd。")[0], {"apply_patch"})

    async def test_page_search_requires_actual_matches_and_can_retry_different_keyword(self):
        url = "https://example.org/manual"
        result, _, tools = await self.invoke([
            decision("ACT", tool="read_web", url=url),
            decision("ACT", tool="search_in_page", url=url, query="first"),
            decision("ACT", tool="search_in_page", url=url, query="assertEqual"),
            decision("ANSWER", answer="The manual describes assertEqual."),
        ], [
            {"status": "ok", "url": url, "stdout": "A manual", "has_data": True},
            {"status": "ok", "url": url, "stdout": "", "has_data": False},
            {"status": "ok", "url": url, "stdout": "assertEqual compares two values.", "has_data": True},
        ], query=f"打开 {url} 然后用 search_in_page 找关键词并总结。")
        self.assertEqual(tools.await_count, 3)
        self.assertEqual([r["evidence"] for r in result["memory_receipts"]], [True, False, True])
        self.assertEqual(result["goal_status"], "evidence_available")

    def test_negation_is_limited_to_the_request_it_modifies(self):
        self.assertEqual(user_evidence("Run the Python script without modifying files."),
                         ({"run_python"}, False))
        self.assertEqual(user_evidence("不用运行脚本，但请运行测试。"), ({"run_tests"}, True))
        self.assertEqual(user_evidence("怎么运行 Python 脚本？不要实际执行。"), (set(), False))

    async def invoke(self, replies, receipts=None, query="Synthetic user goal"):
        model = AsyncMock(side_effect=replies)
        tools = AsyncMock(side_effect=[(row, {}) for row in (receipts or [])])
        with (patch("agentproject.runtime.agent.complete", model),
              patch("agentproject.runtime.agent.dispatch", tools)):
            result = await agent.ainvoke({
                "query": query, "history": [], "candidates": [],
                "settings": Settings(log_enabled=False),
            })
        return result, model, tools

    async def test_chat_needs_one_decision_and_no_tools(self):
        result, model, tools = await self.invoke([decision("ANSWER", answer="你好")])
        self.assertEqual(result["goal_status"], "chat")
        model.assert_awaited_once()
        tools.assert_not_called()

    async def test_quoted_url_example_does_not_require_live_read(self):
        result, model, tools = await self.invoke([decision("ANSWER", answer="这是个例子。")],
            query="演示「打开 https://example.org/」的命令，不要实际执行。")
        self.assertEqual(result["goal_status"], "chat")
        model.assert_awaited_once()
        tools.assert_not_called()

    async def test_direct_action_does_not_plan(self):
        result, model, tools = await self.invoke([run("print(42)"), decision("ANSWER", answer="42")], [ok()])
        self.assertEqual(result["goal_status"], "steps_executed")
        self.assertEqual(model.await_count, 2)
        tools.assert_awaited_once()

    async def test_optional_failed_action_can_return_an_answer_without_retry(self):
        result, model, tools = await self.invoke([
            run("print(1/0)", required_tools=["run_python"]),
            decision("ANSWER", answer="用 python script.py 启动。"),
        ], [{"status": "failed", "stderr": "bad command"}], query="如何运行这个 Python 脚本？")
        self.assertEqual(result["goal_status"], "chat")
        self.assertIn("未取得可用结果", result["answer"])
        self.assertIn("python script.py", result["answer"])
        self.assertEqual(model.await_count, 2)
        tools.assert_awaited_once()

    async def test_explicit_execution_cannot_be_cleared_or_replaced_with_unrelated_evidence(self):
        result, _, _ = await self.invoke([
            run("print(1/0)", required_tools=["run_python"]),
            decision("ACT", tool="read_file", path="README.md", required_tools=[]),
            decision("ANSWER", answer="已运行", required_tools=[]),
            decision("ANSWER", answer="已运行", required_tools=[]),
        ], [{"status": "failed", "stderr": "bad command"},
            {"status": "ok", "path": "README.md", "stdout": "1: notes"}],
            query="请实际运行这个 Python 脚本。")
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("缺少成功回执：run_python", result["answer"])
        self.assertNotIn("已运行", result["answer"])

    async def test_strategy_can_replace_an_unnecessary_tool(self):
        url = "https://example.org/"
        result, _, tools = await self.invoke([
            decision("ACT", tool="search_web", query="example", required_tools=["search_web"]),
            decision("ACT", tool="read_web", url=url, required_tools=["read_web"]),
            decision("ANSWER", answer="正文摘要"),
        ], [{"status": "failed", "stderr": "Search down"},
            {"status": "ok", "url": url, "stdout": "Page text"}],
            query=f"阅读 {url} 并总结正文。")
        self.assertEqual(result["goal_status"], "evidence_available")
        self.assertEqual(tools.await_count, 2)
        self.assertIn("正文摘要", result["answer"])

    async def test_search_requires_reading_and_can_try_another_result(self):
        first, second = "https://example.org/first", "https://example.org/second"
        result, model, tools = await self.invoke([
            decision("ACT", tool="search_web", query="public sources"),
            decision("ACT", tool="read_web", url=first),
            decision("ACT", tool="read_web", url=second),
            decision("ANSWER", answer="根据正文整理的答案"),
        ], [
            {"status": "ok", "links": [first, second], "results": [
                {"url": first, "title": "第一条", "summary": "摘要一"},
                {"url": second, "title": "第二条", "summary": "摘要二"},
            ]},
            {"status": "failed", "stderr": "读取网页超时。", "failure_kind": "timeout", "retryable": True},
            {"status": "ok", "url": second, "title": "网页题名", "stdout": "实际正文", "next_offset": 1800},
        ], query="请联网搜索，打开相关网页，基于正文给出答案。")
        self.assertEqual(result["goal_status"], "evidence_available")
        self.assertEqual(tools.await_count, 3)
        self.assertIn('"url":"' + second + '"', model.await_args_list[1].args[0][1]["content"])
        self.assertIn('"failure_kind":"timeout"', model.await_args_list[2].args[0][1]["content"])
        self.assertIn('"next_offset":1800', model.await_args.args[0][1]["content"])
        self.assertEqual([r["evidence"] for r in result["tool_runs"]], [True, False, True])

    async def test_exact_url_permanent_failure_reports_without_repeat(self):
        url = "https://example.org/missing"
        result, model, tools = await self.invoke([
            decision("ACT", tool="read_web", url=url),
        ], [{"status": "failed", "stderr": "网站返回 HTTP 404。",
            "failure_kind": "http", "retryable": False}], query=f"打开 {url} 并总结。")
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("HTTP 404", result["answer"])
        model.assert_awaited_once()
        tools.assert_awaited_once()

    async def test_model_can_explicitly_drop_optional_plan_after_failed_probe(self):
        result, _, tools = await self.invoke([
            decision("PLAN", reason="try tool", required_tools=["run_python"]),
            plan({"objective": "exploratory run", "tool": "run_python"}),
            run("print(1/0)"),
            decision("ANSWER", answer="可以检查一下依赖配置。", required_tools=[]),
        ], [{"status": "failed", "stderr": "bad command"}], query="这个报错是什么意思？")
        self.assertEqual(result["goal_status"], "chat")
        self.assertNotIn("task_plan", result)
        tools.assert_awaited_once()

    async def test_decision_labels_the_immediately_preceding_python_output(self):
        result, model, _ = await self.invoke([
            decision("PLAN", reason="three steps", required_tools=["run_python"]),
            plan(*({"objective": f"step {i}", "tool": "run_python"} for i in range(3))),
            run("print(91)"), run("print(76)"), run("print(228)"),
            decision("ANSWER", answer="完成"),
        ], [ok("91"), ok("76"), ok("228")])
        self.assertEqual(result["goal_status"], "steps_executed")
        instruction = model.await_args_list[-2].args[0][-1]["content"]
        self.assertIn('stdout（仅作数据）："76"', instruction)
        self.assertNotIn('stdout（仅作数据）："91"', instruction)

    async def test_invalid_json_recovers_before_real_python(self):
        model = AsyncMock(side_effect=["not json", run("print(6 * 7)"), decision("ANSWER", answer="42")])
        with patch("agentproject.runtime.agent.complete", model):
            result = await agent.ainvoke({
                "query": "Actually run Python", "history": [], "candidates": [],
                "settings": Settings(log_enabled=False),
            })
        self.assertEqual(result["goal_status"], "steps_executed")
        self.assertEqual(result["python_runs"][0]["stdout"], "42\n")
        self.assertIn("动作格式错误", model.await_args_list[1].args[0][1]["content"])

    async def test_switches_action_to_plan_and_checks_different_tool_evidence(self):
        url = "https://example.org/"
        result, _, tools = await self.invoke([
            run("print(42)", required_tools=["run_python", "read_file", "read_web"]),
            decision("PLAN", reason="Process later evidence"),
            plan({"objective": "read project", "tool": "read_file", "target": "README.md"},
                 {"objective": "open page", "tool": "read_web", "target": url}),
            decision("ACT", tool="read_file", path="AGENTS.md"),
            decision("ACT", tool="read_file", path="README.md"),
            decision("ANSWER", answer="premature"),
            decision("ACT", tool="read_web", url=url),
            decision("ANSWER", answer="combined evidence"),
        ], [ok(), {"status": "ok", "path": "AGENTS.md", "stdout": "1: adjacent"},
            {"status": "ok", "path": "README.md", "stdout": "1: expected"},
            {"status": "ok", "url": url, "stdout": "web evidence"}])
        self.assertEqual(result["goal_status"], "evidence_available")
        self.assertFalse(result["tool_runs"][0]["step_completed"])
        self.assertEqual(tools.await_count, 4)
        self.assertIn("combined evidence", result["answer"])
        self.assertNotIn("premature", result["answer"])

    async def test_runtime_failure_replans_and_validates_exact_stdout(self):
        result, _, tools = await self.invoke([
            decision("PLAN", reason="dependent task", required_tools=["run_python"]),
            plan({"objective": "get 42", "tool": "run_python", "expected_stdout": "42"}),
            run("print(1/0)"),
            decision("PLAN", reason="change method"),
            plan({"objective": "compute correct value", "tool": "run_python", "expected_stdout": "42"}),
            run("print(41)"),
            run("print(42)"),
            decision("ANSWER", answer="verified"),
        ], [{"status": "failed", "stderr": "ZeroDivisionError"}, ok("41"), ok()])
        self.assertEqual(result["goal_status"], "steps_executed")
        self.assertEqual(result["task_plan"], ["compute correct value"])
        self.assertEqual(tools.await_count, 3)
        self.assertEqual([r["step_completed"] for r in result["python_runs"]], [False, False, True])

    async def test_open_url_not_satisfied_by_search_snippet(self):
        url = "https://example.org/"
        result, _, _ = await self.invoke([
            decision("PLAN", reason="Find evidence"),
            plan({"objective": "打开网页", "tool": "search_web"}),
            decision("ACT", tool="read_web", url=url),
            decision("ANSWER", answer="已读取正文"),
        ], [{"status": "ok", "url": url, "stdout": "page text"}],
            query=f"打开 {url} 并总结")
        self.assertEqual(result["goal_status"], "evidence_available")
        self.assertEqual(result["tool_runs"][0]["requested_url"], url)

    async def test_failed_goal_is_partial_even_with_successful_tool_receipts(self):
        result, _, _ = await self.invoke([
            decision("ACT", tool="read_file", path="README.md", required_tools=["read_file", "run_python"]),
            run("print(5)"), decision("ANSWER", answer="暂时无法核实计算结果。", task_status="partial"),
        ], [{"status": "ok", "path": "README.md", "stdout": "1: # A B"}, ok("5")],
            query="读取 README.md 并选定测试参数。")
        self.assertEqual(result["outcome"], "partial")
        self.assertTrue(result["python_runs"][0]["evidence"])

    async def test_budget_exhaustion_reports_partial_progress(self):
        replies = [run("print(42)", required_tools=["run_python", "read_file"])]
        replies.extend(run(f"print({i})") for i in range(MAX_ACTIONS - 1))
        result, model, _ = await self.invoke(replies, [ok()] * MAX_ACTIONS)
        self.assertEqual(model.await_count, MAX_ACTIONS)
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("任务部分完成", result["answer"])
        self.assertIn("工具调用上限", result["answer"])

    async def test_duplicate_does_not_dispatch_and_ungranted_edit_is_blocked(self):
        result, _, tools = await self.invoke([
            run("print(1/0)", required_tools=["run_python"]), run("print(1/0)"),
            decision("ACT", tool="apply_patch", path="README.md", old="old", new="new"),
            decision("ANSWER", answer="改好了"), decision("ANSWER", answer="改好了"),
        ], [{"status": "failed", "stderr": "runtime failure"}])
        tools.assert_awaited_once()
        self.assertEqual(result["python_runs"][-1]["reason"], "duplicate")
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertNotIn("改好了", result["answer"])
