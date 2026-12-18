//! Bailian function definitions and translation to Freefall desktop commands.
use super::diagnostic;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

fn function(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({"type":"function","function":{
        "name":name,"description":description,
        "parameters":{"type":"object","properties":properties,"required":required}
    }})
}

pub(super) fn tools(normalized: bool) -> Value {
    let pixel = json!({"type":"integer","description":"Screenshot pixel"});
    let pos = if normalized {
        json!({"type":"integer","description":"Single integer from 0 to 1000 on this axis"})
    } else {
        pixel.clone()
    };
    let button = json!({"type":"string","enum":["left","right","middle"]});
    let key = json!({"type":"string","description":"One key, e.g. enter, tab, ctrl, shift, f5, a"});
    let text = json!({"type":"string"});
    let duration =
        json!({"seconds":{"type":"number","description":"Duration in seconds, up to 2 per call"}});
    Value::Array(vec![
        function(
            "click",
            "Click the center of a visible target. Default is a single left click.",
            json!({"x":pos,"y":pos,"button":button,"count":{"type":"integer","description":"1, 2 or 3 clicks"}}),
            &["x", "y"],
        ),
        function(
            "type_text",
            "Type literal text into the focused application. Never use for replies.",
            json!({"text":text}),
            &["text"],
        ),
        function(
            "annotate",
            "Draw a blue line between two screenshot pixel positions.",
            json!({"x":pixel,"y":pixel,"end_x":pixel,"end_y":pixel}),
            &["x", "y", "end_x", "end_y"],
        ),
        function(
            "move",
            "Move the pointer to a target without clicking.",
            json!({"x":pos,"y":pos}),
            &["x", "y"],
        ),
        function(
            "drag",
            "Drag from (x,y) to (end_x,end_y) and release. Default button is left.",
            json!({"x":pos,"y":pos,"end_x":pos,"end_y":pos,"button":button}),
            &["x", "y", "end_x", "end_y"],
        ),
        function(
            "scroll",
            "Scroll at optional (x,y) or current pointer. Supply dx or dy. One notch is 40 units.",
            json!({"x":pos,"y":pos,"dx":{"type":"integer","description":"Positive left, negative right"},
                   "dy":{"type":"integer","description":"Positive up, negative down, e.g. -120"}}),
            &[],
        ),
        function(
            "hold",
            "Hold one key or mouse button until release. For a button optionally specify (x,y).",
            json!({"key":key,"button":button,"x":pos,"y":pos}),
            &[],
        ),
        function(
            "press",
            "Press and release one key.",
            json!({"key":key}),
            &["key"],
        ),
        function(
            "hotkey",
            "Press a shortcut, modifiers first and main key last, e.g. [\"ctrl\",\"c\"].",
            json!({"keys":{"type":"array","items":text}}),
            &["keys"],
        ),
        function(
            "release",
            "Release a held key or mouse button. Omit both to release all.",
            json!({"key":key,"button":button}),
            &[],
        ),
        function(
            "wait",
            "Wait before the next step, e.g. while a page loads.",
            duration.clone(),
            &["seconds"],
        ),
        function(
            "sleep",
            "Pause execution for the requested time.",
            duration,
            &["seconds"],
        ),
        function(
            "confirm",
            "Show an Allow/Deny dialog only when the user explicitly requests confirmation. Await the result.",
            json!({"title":text,"detail":text}),
            &["title"],
        ),
        function(
            "hangup",
            "Disconnect Freefall only when the user explicitly asks to end this session.",
            json!({}),
            &[],
        ),
        function(
            "text1",
            "Show text on the overlay at screenshot pixels (x,y), without typing into the app.",
            json!({"x":pixel,"y":pixel,"text":text,"size":{"type":"number"},"color":text}),
            &["x", "y", "text"],
        ),
    ])
}

// Qwen sometimes emits {"x":[23],"y":[965]} even with an integer schema.
// Unwrap only unambiguous singletons before scaling to screenshot pixels.
fn coordinate(mut value: &Value) -> Value {
    while let Some([inner]) = value.as_array().map(Vec::as_slice) {
        value = inner;
    }
    if let Some(text) = value.as_str() {
        let text = text.trim();
        let scalar = text
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(text);
        if let Ok(n) = scalar.trim().parse::<f64>()
            && let Some(number) = serde_json::Number::from_f64(n)
        {
            return Value::Number(number);
        }
    }
    value.clone()
}

fn coordinate_pair(value: &Value) -> Option<(f64, f64)> {
    let [a, b] = value.as_array()?.as_slice() else {
        return None;
    };
    Some((coordinate(a).as_f64()?, coordinate(b).as_f64()?))
}

// Voice calls can repeat the whole point in either axis. For example,
// x=[24,975] can arrive with y=975, y=[24,975], or y=[975,24].
fn unpack_point(command: &mut Value, name: &str) {
    let x = &command["x"];
    let y = &command["y"];
    let point = match (coordinate_pair(x), coordinate_pair(y)) {
        (Some((a, b)), Some(other)) if other == (a, b) || other == (b, a) => (a, b),
        (Some((a, b)), None) if y.is_null() || y.as_f64() == Some(b) => (a, b),
        (None, Some((a, b))) if x.is_null() || x.as_f64() == Some(a) => (a, b),
        (None, Some((a, b))) if x.as_f64() == Some(b) => (b, a),
        _ => return,
    };
    command["x"] = json!(point.0);
    command["y"] = json!(point.1);
    diagnostic(
        if name == "click" {
            "click_pair_coordinates"
        } else {
            "pointer_pair_coordinates"
        },
        json!({"tool":name}),
    );
}

fn point(args: &Value, name: &str, x: &str, y: &str) -> Value {
    let mut p = json!({});
    for (axis, name) in [("x", x), ("y", y)] {
        if let Some(v) = args.get(name) {
            p[axis] = coordinate(v);
        }
    }
    if p["x"].is_array() || p["y"].is_array() {
        unpack_point(&mut p, name);
    } else if args[x].is_array() || args[y].is_array() {
        diagnostic(
            if name == "click" {
                "click_array_coordinates"
            } else {
                "pointer_array_coordinates"
            },
            json!({"tool":name}),
        );
    }
    p
}

fn hotkey_keys(keys: &Value) -> Result<Vec<String>> {
    let mut keys: Vec<String> = if let Some(chord) = keys.as_str() {
        chord.split('+').map(|key| key.trim().to_owned()).collect()
    } else {
        serde_json::from_value(keys.clone()).context("Expected a shortcut key array")?
    };
    ensure!(!keys.is_empty(), "Missing shortcut keys");
    for k in &mut keys {
        k.make_ascii_lowercase();
    }
    Ok(keys)
}

pub(super) fn parse_command(event: &Value) -> Result<Value> {
    let name = event["name"].as_str().context("Missing tool name")?;
    let raw = event["arguments"].as_str().unwrap_or("");
    let args: Value = if raw.trim().is_empty() && matches!(name, "release" | "hangup") {
        json!({})
    } else {
        serde_json::from_str(raw).context("Invalid tool arguments")?
    };
    let text = |key: &str| args[key].as_str().context("Missing string argument");
    let optional = |cmd: &mut Value, keys: &[&str]| {
        for key in keys {
            if !args[*key].is_null() {
                cmd[*key] = args[*key].clone();
            }
        }
    };
    let mut cmd = json!({"type":format!("computer.{name}")});
    match name {
        "click" | "move" | "scroll" | "hold" => {
            let p = point(&args, name, "x", "y");
            for axis in ["x", "y"] {
                if let Some(v) = p.get(axis) {
                    cmd[axis] = v.clone();
                }
            }
            match name {
                "click" => optional(&mut cmd, &["button", "count"]),
                "hold" => optional(&mut cmd, &["key", "button"]),
                "scroll" => {
                    ensure!(
                        args.get("dx").is_some() || args.get("dy").is_some(),
                        "Specify dx or dy for scroll"
                    );
                    for axis in ["dx", "dy"] {
                        if let Some(v) = args.get(axis) {
                            cmd[axis] = coordinate(v);
                        }
                    }
                }
                _ => {}
            }
        }
        "drag" => {
            cmd["from"] = point(&args, name, "x", "y");
            cmd["to"] = point(&args, name, "end_x", "end_y");
            ensure!(
                cmd["to"].get("x").is_some() && cmd["to"].get("y").is_some(),
                "Missing drag endpoint"
            );
            optional(&mut cmd, &["button"]);
        }
        "press" => cmd["key"] = json!(text("key")?),
        "hotkey" => cmd["keys"] = json!(hotkey_keys(&args["keys"])?),
        "release" => optional(&mut cmd, &["key", "button"]),
        "wait" | "sleep" => {
            let seconds = coordinate(&args["seconds"]);
            cmd["duration"] = json!(seconds.as_f64().context("Missing seconds")?);
        }
        "confirm" => {
            cmd["title"] = json!(text("title")?);
            optional(&mut cmd, &["detail"]);
        }
        "hangup" => {}
        "type_text" => cmd = json!({"type":"computer.text","text":text("text")?}),
        "text1" => {
            cmd = json!({"type":"computer.ink","tool":"text1","text":text("text")?,
                "points":[[coordinate(&args["x"]),coordinate(&args["y"])]]});
            optional(&mut cmd, &["color", "size"]);
        }
        "annotate" => {
            cmd = json!({"type":"computer.ink","tool":"pen","color":"blue","size":4,"points":[
                [coordinate(&args["x"]),coordinate(&args["y"])],
                [coordinate(&args["end_x"]),coordinate(&args["end_y"])]
            ]})
        }
        _ => bail!("Unknown desktop tool"),
    }
    Ok(cmd)
}

// Scale positions once. The Windows backend maps screenshot pixels to the
// physical desktop. Wheel distances and ink coordinates are already in pixels.
pub(super) fn to_screen_pixels(command: &mut Value, (width, height): (u32, u32)) {
    let scale = |point: &mut Value| {
        for (axis, extent) in [("x", width), ("y", height)] {
            if let Some(n) = point[axis].as_f64() {
                point[axis] = json!((n * f64::from(extent) / 1000.0).round());
            }
        }
    };
    match command["type"].as_str() {
        Some("computer.click" | "computer.move" | "computer.hold" | "computer.scroll") => {
            scale(command)
        }
        Some("computer.drag") => {
            scale(&mut command["from"]);
            scale(&mut command["to"]);
        }
        _ => {}
    }
}
