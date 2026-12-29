import asyncio

from app.core.local_queue import LocalQueue, check_deadline, remaining


def test_overload_disconnect_and_retry():
    async def run():
        q = LocalQueue(capacity=1, timeout=2)
        responses = []
        release = asyncio.Event()

        async def app(scope, receive, send):
            assert (await receive())["body"] == b"data"
            await release.wait()
            await send(dict(type="http.response.start", status=200))

        async def send(m):
            if m["type"] == "http.response.start":
                responses.append(m["status"])

        async def block():
            await asyncio.Future()

        async def go(recv=block):
            await q.serve(app, {}, recv, send, b"data")

        first = asyncio.create_task(go())
        await asyncio.sleep(0.01)
        disconnect = asyncio.Event()

        async def watch():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        second = asyncio.create_task(go(watch))
        await asyncio.sleep(0.01)
        await go()
        assert responses == [503]
        disconnect.set()
        await second
        assert q.active == 1
        q.timeout = 0.02
        await go()
        assert responses == [503, 504]
        release.set()
        await first
        await go()
        assert q.active == 0 and responses[-2:] == [200, 200] and q.peak == 1

    asyncio.run(run())


def test_deadline_resets():
    async def run():
        q = LocalQueue(timeout=0.01)

        async def app(*args):
            await asyncio.sleep(0.03)
            check_deadline()

        async def block():
            await asyncio.Future()

        try:
            await q.serve(app, {}, block, None, b"")
        except TimeoutError:
            pass
        else:
            raise AssertionError("Missing deadline")
        assert remaining() == float("inf") and q.active == 0

    asyncio.run(run())
