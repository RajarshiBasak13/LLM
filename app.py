from flask import Flask, render_template, request, Response, redirect
import json
import torch
import threading
from model.model import get_response, userStopCriteria

app = Flask(__name__)
queue = []

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/stop")
def stop():
    userStopCriteria.user_continue.set()
    userStopCriteria.is_not_available.clear()
    return "stopped"


@app.route("/is_available")
def is_available():
    if userStopCriteria.is_not_available.is_set()==False:
        return Response(json.dumps({"available":True}), mimetype="appliaction/json")
    else:
        return Response(json.dumps({"available":False}), mimetype="appliaction/json")



@app.route("/generate")
def generate():
    prompt = request.args.get("prompt")

    userStopCriteria.is_not_available.set()

    with open('queries.txt','a') as f:
        f.write(prompt+"    ")

    streamer = get_response(prompt=prompt)
    def stream():
        full=""
        for token in streamer:
            if "." in  token:
                token = ". \n".join(token.split("."))
            full+=token
            yield f"data:{json.dumps({'t':token})}\n\n"
        yield f"data:{json.dumps({'done':True})}\n\n"
        userStopCriteria.user_continue.clear()
        userStopCriteria.is_not_available.clear()
        print(repr(full))


    return Response(stream(), mimetype="text/event-stream",headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # VERY IMPORTANT
        })


if __name__ == "__main__":
    app.run(port=5000,debug=True, threaded=True,use_reloader=False)
