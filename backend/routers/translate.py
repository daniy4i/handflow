from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["translate"])


@router.websocket("/ws/translate")
async def translate_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            await websocket.send_json(
                {
                    "type": "translation",
                    "raw": payload,
                    "text": "",
                }
            )
    except WebSocketDisconnect:
        return
