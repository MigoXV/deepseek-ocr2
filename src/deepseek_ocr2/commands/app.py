import typer
import uvicorn

from deepseek_ocr2.servicer.servicer import create_app

app = typer.Typer()


@app.command()
def serve(
    model_path: str = typer.Argument(..., envvar="MODEL_PATH", help="模型路径"),
    host: str = typer.Option("0.0.0.0", help="监听地址"),
    port: int = typer.Option(8000, help="监听端口"),
):
    uvicorn.run(create_app(model_path=model_path), host=host, port=port, reload=False)


def main():
    app()


if __name__ == "__main__":
    app()
