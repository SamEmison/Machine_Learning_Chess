extends Control
# ChessML board. The Python server owns the rules; this script only draws
# what the server sends back and reports the player's clicks.

const FILES := "abcdefgh"
const SYMBOLS := {"k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
const LIGHT := Color("eeeed2")
const DARK := Color("769656")
const SELECTED := Color("f6f669")
const TARGET := Color("a9c8e8")
const LAST_MOVE := Color("d9c75f")

var http := HTTPRequest.new()
var server_input := LineEdit.new()
var code_input := LineEdit.new()
var status := Label.new()
var squares := {}      # "e2" -> Button
var pieces := {}       # "e2" -> FEN letter such as "P" or "k"
var legal_moves := []
var last_move := ""
var selected := ""
var game_id := ""
var busy := false


func _ready() -> void:
	add_child(http)
	http.timeout = 30.0

	var layout := VBoxContainer.new()
	layout.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT, Control.PRESET_MODE_MINSIZE, 16)
	add_child(layout)

	server_input.text = "http://127.0.0.1:8000"
	server_input.placeholder_text = "Server address"
	layout.add_child(server_input)

	code_input.placeholder_text = "Invite code"
	code_input.secret = true
	layout.add_child(code_input)

	var buttons := HBoxContainer.new()
	layout.add_child(buttons)
	_add_button(buttons, "New game", _new_game)
	_add_button(buttons, "Resign", _resign)

	status.text = "Enter your invite code, then press New game."
	status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	layout.add_child(status)

	var notice := Label.new()
	notice.text = "Your games can be watched live and are saved to train the AI."
	notice.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	layout.add_child(notice)

	_build_board(layout)


func _add_button(parent: Node, text: String, action: Callable) -> void:
	var button := Button.new()
	button.text = text
	button.pressed.connect(action)
	parent.add_child(button)


func _build_board(parent: Node) -> void:
	var font := SystemFont.new()
	font.font_names = PackedStringArray(["Segoe UI Symbol", "Apple Symbols", "DejaVu Sans"])

	var grid := GridContainer.new()
	grid.columns = 8
	grid.add_theme_constant_override("h_separation", 0)
	grid.add_theme_constant_override("v_separation", 0)
	grid.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	parent.add_child(grid)

	# Rank 8 is drawn first, so White sits at the bottom.
	for rank in range(8, 0, -1):
		for file in 8:
			var square_name := FILES[file] + str(rank)
			var button := Button.new()
			button.custom_minimum_size = Vector2(72, 72)
			button.focus_mode = Control.FOCUS_NONE
			button.add_theme_font_override("font", font)
			button.add_theme_font_size_override("font_size", 46)
			button.add_theme_constant_override("outline_size", 4)
			button.pressed.connect(_on_square.bind(square_name))
			grid.add_child(button)
			squares[square_name] = button
	_draw_board()


func _draw_board() -> void:
	for square_name in squares:
		var button: Button = squares[square_name]
		var file := FILES.find(square_name[0])
		var rank := int(square_name[1])
		var color := LIGHT if (file + rank) % 2 == 0 else DARK

		if last_move != "" and (square_name == last_move.substr(0, 2) or square_name == last_move.substr(2, 2)):
			color = LAST_MOVE
		if selected != "":
			if square_name == selected:
				color = SELECTED
			elif _find_move(selected, square_name) != "":
				color = TARGET

		var box := StyleBoxFlat.new()
		box.bg_color = color
		for state in ["normal", "hover", "pressed"]:
			button.add_theme_stylebox_override(state, box)

		var piece: String = pieces.get(square_name, "")
		# ︎ asks for a plain symbol instead of an emoji.
		button.text = "" if piece == "" else SYMBOLS[piece.to_lower()] + "︎"

		var is_white := piece != "" and piece == piece.to_upper()
		var fill := Color.WHITE if is_white else Color.BLACK
		for state in ["font_color", "font_hover_color", "font_pressed_color", "font_hover_pressed_color"]:
			button.add_theme_color_override(state, fill)
		button.add_theme_color_override("font_outline_color", Color.BLACK if is_white else Color.WHITE)


func _find_move(from: String, to: String) -> String:
	if legal_moves.has(from + to):
		return from + to
	if legal_moves.has(from + to + "q"):  # pawns promote to a queen
		return from + to + "q"
	return ""


func _on_square(square_name: String) -> void:
	if busy or legal_moves.is_empty():
		return

	var move := "" if selected == "" else _find_move(selected, square_name)
	if move != "":
		selected = ""
		_draw_board()
		status.text = "ChessML is thinking..."
		_send("/games/%s/move" % game_id, {"move": move})
		return

	var piece: String = pieces.get(square_name, "")
	var own_piece := piece != "" and piece == piece.to_upper()
	selected = square_name if own_piece and square_name != selected else ""
	_draw_board()


func _new_game() -> void:
	if not busy:
		status.text = "Starting a new game..."
		_send("/games", {})


func _resign() -> void:
	if not busy and game_id != "" and not legal_moves.is_empty():
		_send("/games/%s/resign" % game_id, {})


func _send(path: String, body: Dictionary) -> void:
	busy = true
	var url := server_input.text.strip_edges().trim_suffix("/") + path
	var headers := PackedStringArray([
		"Content-Type: application/json",
		"x-invite-code: " + code_input.text.strip_edges(),
	])

	if http.request(url, headers, HTTPClient.METHOD_POST, JSON.stringify(body)) != OK:
		status.text = "Could not send. Check the server address."
		busy = false
		return

	var response: Array = await http.request_completed
	busy = false

	if response[0] != HTTPRequest.RESULT_SUCCESS:
		status.text = "Could not reach the server. Is it running?"
		return

	var data = JSON.parse_string(response[3].get_string_from_utf8())
	if typeof(data) != TYPE_DICTIONARY:
		status.text = "The server sent an unexpected reply."
		return

	if response[1] != 200:
		status.text = str(data.get("error", "Request failed."))
		return

	_apply_state(data)


func _apply_state(data: Dictionary) -> void:
	game_id = data["game_id"]
	legal_moves = data["legal_moves"]
	var moves: Array = data["moves"]
	last_move = "" if moves.is_empty() else str(moves.back())
	selected = ""
	_read_fen(data["fen"])
	_draw_board()

	if data["game_over"]:
		var messages := {"1-0": "You won!", "0-1": "ChessML won.", "1/2-1/2": "Draw."}
		status.text = messages.get(data["result"], "Game over.")
	elif data["check"]:
		status.text = "Check! Your turn."
	else:
		status.text = "Your turn. You play White."


func _read_fen(fen: String) -> void:
	pieces.clear()
	var rows := fen.get_slice(" ", 0).split("/")
	for row in 8:
		var file := 0
		for symbol in rows[row]:
			if symbol.is_valid_int():
				file += int(symbol)
			else:
				pieces[FILES[file] + str(8 - row)] = symbol
				file += 1
