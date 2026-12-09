import logging
import math
import socket
import threading
import time
from typing import Dict, Optional, Tuple

import websockets.sync.client
from typing_extensions import override

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        *,
        connect_timeout: Optional[float] = None,
        request_timeout: Optional[float] = None,
    ) -> None:
        for timeout in (connect_timeout, request_timeout):
            if timeout is not None and not 0 < timeout < math.inf:
                raise ValueError("WebSocket timeout must be positive and finite or None")
        self._connect_timeout = connect_timeout
        self._request_timeout = request_timeout
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._timed_out = False
        self._in_flight = threading.Event()
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        deadline = time.monotonic() + self._connect_timeout if self._connect_timeout is not None else math.inf
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out connecting to {self._uri}")
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri,
                    open_timeout=min(10.0, remaining),
                    close_timeout=1.0,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                )
                try:
                    timeout = min(deadline - time.monotonic(), self._request_timeout or math.inf)
                    metadata = msgpack_numpy.unpackb(conn.recv(timeout=timeout if math.isfinite(timeout) else None))
                except BaseException:
                    conn.close()
                    raise
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(min(5.0, max(0, deadline - time.monotonic())))

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        if self._timed_out:
            raise RuntimeError("WebSocket request expired; open a new connection")
        data = self._packer.pack(obs)
        # websockets' synchronous send has no timeout parameter. Shutdown interrupts a
        # blocked sendall without changing the timeout on the library's reader thread.
        self._in_flight.set()
        timer = None
        deadline = None
        if self._request_timeout is not None:
            deadline = time.monotonic() + self._request_timeout
            timer = threading.Timer(self._request_timeout, self._expire_request)
            timer.daemon = True
            timer.start()
        try:
            self._ws.send(data)
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            response = self._ws.recv(timeout=remaining)
        except TimeoutError:
            self._timed_out = True
            raise
        except Exception as error:
            if self._timed_out:
                raise TimeoutError("WebSocket inference timed out") from error
            raise
        finally:
            if timer is not None:
                timer.cancel()
            self._in_flight.clear()
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def _expire_request(self):
        self._timed_out = True
        try:
            self._ws.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # Already disconnected.

    @override
    def reset(self) -> None:
        pass

    def close(self) -> None:
        if self._in_flight.is_set():
            self._expire_request()
        self._ws.close()
