"""Test Agent evaluation system for RAGine."""
import asyncio
import logging

logging.basicConfig(level=logging.WARNING)  # quiet

from ragine import Engine, MetricsCollector, MetricsReport, Timer

TEST_DOC = """# Python异步编程

## asyncio基础

asyncio是Python 3.4引入的标准库，用于编写单线程并发代码。
核心概念是事件循环（event loop），它在单个线程中调度协程的执行。

## async/await语法

async def定义协程函数，await在协程内等待另一个协程完成。
协程不会阻塞事件循环，而是将控制权交还给循环。

## 并发执行

asyncio.gather()可以同时运行多个协程，asyncio.create_task()创建后台任务。
对于CPU密集型任务，应使用run_in_executor()将任务放到线程池执行。

## 常见陷阱

1. 在协程内调用阻塞函数（如time.sleep）会卡住整个事件循环
2. 忘记await协程调用只会返回协程对象而不执行
3. 在非协程代码中直接调用协程函数不会启动事件循环
"""


async def test_collector_api():
    """Test standalone MetricsCollector API."""
    print("[1] MetricsCollector API...")
    col = MetricsCollector(log_dir="/tmp/ragine_test_metrics")

    # simulate 3 queries
    for i, q in enumerate(["什么是asyncio", "asyncio常见错误", "如何并发执行协程"]):
        col.start_query(q)

        with Timer() as t:
            await asyncio.sleep(0.01)  # simulate retrieval
        col.record_stage("retrieve", t.ms, items_out=15 + i)

        with Timer() as t:
            await asyncio.sleep(0.005)  # simulate rerank
        col.record_stage("rerank", t.ms, items_in=15 + i, items_out=5)

        with Timer() as t:
            await asyncio.sleep(0.02)  # simulate generate
        col.record_stage("generate", t.ms, items_in=5, items_out=3)

        col.count_llm_call()
        col.finish_query(success=True, answer_length=300, confidence=0.85, citations_used=3)

    report = col.report()
    print(f"    queries={report.total_queries}, success_rate={report.success_rate:.1%}")
    print(f"    avg_total_ms={report.avg_total_ms:.0f}, p95={report.p95_total_ms:.0f}")
    print(f"    stages: {len(report.stage_summaries)}")
    assert report.total_queries == 3
    assert report.success_rate == 1.0
    assert len(report.stage_summaries) == 3

    # test report string
    s = report.format()
    assert "Query Outcomes" in s
    assert "Per-Stage Breakdown" in s
    print("    ✅ Collector API OK")

    # test dict export
    d = report.to_dict()
    assert d["total_queries"] == 3
    assert "stages" in d
    print("    ✅ Dict export OK")


async def test_engine_with_eval():
    """Test Engine with eval_mode enabled."""
    print("[2] Engine with eval_mode...")
    engine = Engine(eval_mode=True)
    assert engine.collector is not None

    # ingest
    chunks = await engine.ingest_text(TEST_DOC, "async_python.md")
    print(f"    ingested {len(chunks)} chunks")

    # query
    answer = await engine.query("asyncio的常见陷阱有哪些")
    print(f"    answer: {len(answer.content)} chars, {len(answer.sources)} sources")

    # report
    report_str = engine.metrics_report()
    print(report_str)
    assert "Query Outcomes" in report_str
    assert "Success" in report_str
    assert "100.0%" in report_str
    print("    ✅ Engine eval mode OK")

    # json report
    d = engine.metrics_json()
    assert d["success_rate"] == 1.0
    assert len(d["stages"]) >= 3  # retrieve, rerank, generate
    print("    ✅ JSON report OK")


async def test_enable_eval_later():
    """Test enabling eval after engine creation."""
    print("[3] Enable eval after creation...")
    engine = Engine()
    assert engine.collector is None

    # enable mid-session
    engine.enable_eval()
    assert engine.collector is not None

    chunks = await engine.ingest_text(TEST_DOC, "async_python2.md")
    answer = await engine.query("什么是事件循环")

    report = engine.metrics_report()
    print(report)
    assert engine.collector.query_count == 1
    print("    ✅ Late eval enable OK")


async def test_empty_report():
    """Test report on empty collector."""
    print("[4] Empty report...")
    col = MetricsCollector()
    r = col.report()
    assert r.total_queries == 0
    s = r.format()
    assert "No queries" in s
    print("    ✅ Empty report OK")


async def test_error_query():
    """Test metric collection on query error."""
    print("[5] Error query metric...")
    engine = Engine(eval_mode=True)

    # Force an error by querying without ingestion (retriever will return empty)
    answer = await engine.query("这个问题没有数据")
    # empty results should still succeed (answer says no passages)
    report = engine.metrics_report()
    assert "100.0%" in report or "1/1" in report or engine.collector.query_count == 1
    print(f"    ✅ Error query handled (queries={engine.collector.query_count})")


async def test_timer_class():
    """Test Timer context manager."""
    print("[6] Timer utility...")
    with Timer() as t:
        await asyncio.sleep(0.05)
    assert t.ms > 40  # at least 40ms
    print(f"    measured={t.ms:.0f}ms ✅")


async def main():
    await test_collector_api()
    await test_engine_with_eval()
    await test_enable_eval_later()
    await test_empty_report()
    await test_error_query()
    await test_timer_class()
    print()
    print("=" * 60)
    print("All eval tests passed! ✅")
    print("=" * 60)


asyncio.run(main())
