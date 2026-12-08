//! A developer console: a box at the top of the screen, opened and closed with the tilde key
//! (`~`, the key left of `1`), where commands are typed and run.
//!
//! The game registers its commands - a name, any shorter aliases, a line of help - and passes
//! the window's events to [`Console::handle_event`], and calls [`Console::update`] every frame
//! (for the caret's blink). While the console is open it takes every key:
//!
//! - typing, with the caret moved by Left and Right, Home and End (Ctrl+Left and Ctrl+Right a word
//!   at a time), Backspace and Delete (with Ctrl, a word);
//! - Enter runs the line; Up and Down go through the lines run before;
//! - Tab completes a command's name, or lists the names that fit;
//! - Ctrl+L clears the box; Escape or `~` closes it.
//!
//! A line naming a registered command comes back as an [`Invocation`] for the game to carry out,
//! and the game answers with [`Console::print`], or [`Console::print_error`] if it could not.
//! `help` and `clear` are the console's own. Lines typed, answers and errors are each their own
//! colour.
//!
//! The game should stand still while the console is open: pause its scene with
//! [`Scene::set_paused`](crate::scene::Scene::set_paused) when [`ConsoleInput::Toggled`] comes
//! back (or each frame from [`Console::is_open`]), and leave its own clocks alone meanwhile.
//!
//! ```no_run
//! # use fyrox_impl::{console::{Console, ConsoleCommand, ConsoleInput}, gui::UserInterface};
//! # fn example(ui: &mut UserInterface, event: &fyrox_impl::event::WindowEvent) {
//! let mut console = Console::new();
//! console.register(ConsoleCommand::new("togglenoclip", "Fly through everything").with_alias("tnc"));
//! console.build(ui);
//! // Then for every window event:
//! if let ConsoleInput::Run(invocation) = console.handle_event(ui, event) {
//!     if invocation.command == "togglenoclip" {
//!         console.print(ui, "No clip on");
//!     }
//! }
//! # }
//! ```

use crate::{
    core::{color::Color, pool::Handle},
    event::{ElementState, WindowEvent},
    gui::{
        border::BorderBuilder,
        brush::Brush,
        grid::{Column, GridBuilder, Row},
        stack_panel::StackPanelBuilder,
        text::{Text, TextBuilder, TextMessage},
        widget::{WidgetBuilder, WidgetMessage},
        HorizontalAlignment, Thickness, UiNode, UserInterface, VerticalAlignment,
    },
    keyboard::{KeyCode, PhysicalKey},
};
use std::collections::VecDeque;

/// How many lines of output the console keeps and shows.
const SHOWN_LINES: usize = 12;
/// How many lines run before it remembers.
const HISTORY: usize = 64;
/// How long the caret is shown, then hidden, as it blinks, in seconds.
const BLINK: f32 = 0.53;
/// Its type's size.
const FONT_SIZE: f32 = 16.0;

/// Its colours: the backing, the line under it, the header, lines typed, answers, errors and the
/// line being typed.
const BACKING: Color = Color::from_rgba(10, 12, 16, 215);
const ACCENT: Color = Color::opaque(214, 160, 72);
const HEADER: Color = Color::opaque(140, 146, 154);
const TYPED: Color = Color::opaque(150, 170, 190);
const ANSWER: Color = Color::opaque(225, 228, 232);
const ERROR: Color = Color::opaque(240, 120, 104);
const PROMPT: Color = Color::WHITE;

/// A command the console knows: its name, any other names for it, how it is used, and what it
/// does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleCommand {
    pub name: String,
    pub aliases: Vec<String>,
    /// Its arguments, as `help` shows them, e.g. `<x> <z>`; empty if it takes none.
    pub usage: String,
    pub help: String,
}

impl ConsoleCommand {
    pub fn new(name: impl Into<String>, help: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            aliases: Vec::new(),
            usage: String::new(),
            help: help.into(),
        }
    }

    /// Another name it answers to, as `tnc` for `togglenoclip`.
    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.aliases.push(alias.into());
        self
    }

    pub fn with_usage(mut self, usage: impl Into<String>) -> Self {
        self.usage = usage.into();
        self
    }

    fn answers_to(&self, word: &str) -> bool {
        self.name.eq_ignore_ascii_case(word) || self.aliases.iter().any(|a| a.eq_ignore_ascii_case(word))
    }
}

/// A registered command typed into the console, for the game to carry out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    /// The command's own name, whichever of its names was typed.
    pub command: String,
    pub args: Vec<String>,
    /// The line as typed.
    pub line: String,
}

/// What became of a window event given to the console.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsoleInput {
    /// Not the console's: the game should handle it as usual.
    Ignored,
    /// Taken by the console (typed into it, or anything else while it is open).
    Consumed,
    /// The console opened (true) or closed (false).
    Toggled(bool),
    /// A command to carry out.
    Run(Invocation),
}

/// What a line of the console's output is, which sets its colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Typed,
    Answer,
    Error,
}

/// The console: its commands, the line being typed, what it has printed, and its box on screen.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Console {
    commands: Vec<ConsoleCommand>,
    open: bool,
    line: String,
    /// Where the caret is in the line, in bytes, on a character's boundary.
    caret: usize,
    history: Vec<String>,
    /// Which line of the history is shown, while going through it.
    browsing: Option<usize>,
    output: VecDeque<(String, Kind)>,
    /// Whether Ctrl is held.
    ctrl: bool,
    /// How long the caret has been in its blink.
    blink: f32,
    panel: Handle<UiNode>,
    lines: Vec<Handle<Text>>,
    prompt: Handle<Text>,
    width: f32,
}

impl Console {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a command. A name or alias already taken is taken over by the new one.
    pub fn register(&mut self, command: ConsoleCommand) {
        let names: Vec<String> = std::iter::once(command.name.clone()).chain(command.aliases.iter().cloned()).collect();
        for existing in &mut self.commands {
            existing.aliases.retain(|a| !names.iter().any(|n| n.eq_ignore_ascii_case(a)));
        }
        self.commands.retain(|c| !names.iter().any(|n| n.eq_ignore_ascii_case(&c.name)));
        self.commands.push(command);
    }

    pub fn commands(&self) -> &[ConsoleCommand] {
        &self.commands
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Puts its box into `ui`, hidden until it is opened.
    pub fn build(&mut self, ui: &mut UserInterface) {
        let ctx = &mut ui.build_ctx();
        let text = |ctx: &mut _, color: Color, words: &str| {
            TextBuilder::new(WidgetBuilder::new().with_foreground(Brush::Solid(color).into()))
                .with_font_size(FONT_SIZE.into())
                .with_text(words)
                .build(ctx)
        };
        // A header: what it is on the left, how to use it on the right.
        let title = text(ctx, ACCENT, "Console");
        let hint = text(ctx, HEADER, "help lists the commands  ·  Tab completes  ·  ~ or Esc closes");
        ctx[hint].set_horizontal_alignment(HorizontalAlignment::Right);
        ctx[hint].set_column(1);
        let header = GridBuilder::new(
            WidgetBuilder::new()
                .with_margin(Thickness { left: 0.0, top: 0.0, right: 0.0, bottom: 6.0 })
                .with_child(title)
                .with_child(hint),
        )
        .add_row(Row::auto())
        .add_column(Column::auto())
        .add_column(Column::stretch())
        .build(ctx);
        // The output, a line to a text, each in its kind's colour; always as many, so the box
        // stays one height.
        self.lines = (0..SHOWN_LINES).map(|_| text(ctx, ANSWER, "")).collect();
        self.prompt = text(ctx, PROMPT, "");
        let mut column = WidgetBuilder::new()
            .with_margin(Thickness { left: 12.0, top: 8.0, right: 12.0, bottom: 10.0 })
            .with_child(header);
        for &line in &self.lines {
            column = column.with_child(line);
        }
        let column = StackPanelBuilder::new(column.with_child(self.prompt)).build(ctx);
        // Ruled off from the scene below by a line in the accent colour.
        self.panel = BorderBuilder::new(
            WidgetBuilder::new()
                .with_visibility(false)
                .with_horizontal_alignment(HorizontalAlignment::Left)
                .with_vertical_alignment(VerticalAlignment::Top)
                .with_background(Brush::Solid(BACKING).into())
                .with_foreground(Brush::Solid(ACCENT).into())
                .with_child(column),
        )
        .with_stroke_thickness(Thickness { left: 0.0, top: 0.0, right: 0.0, bottom: 2.0 }.into())
        .build(ctx)
        .to_base();
        self.width = 0.0;
        self.redraw(ui);
    }

    /// Opens or closes it.
    pub fn set_open(&mut self, ui: &mut UserInterface, open: bool) {
        self.open = open;
        self.browsing = None;
        self.blink = 0.0;
        self.fit(ui);
        ui.send(self.panel, WidgetMessage::Visibility(open));
        self.redraw(ui);
    }

    /// Blinks the caret, and keeps the box as wide as the screen: every frame, `dt` seconds on.
    pub fn update(&mut self, ui: &mut UserInterface, dt: f32) {
        if !self.open {
            return;
        }
        self.fit(ui);
        let shown = self.caret_shown();
        self.blink = (self.blink + dt) % (2.0 * BLINK);
        if shown != self.caret_shown() {
            self.redraw(ui);
        }
    }

    /// Prints a line (or several) in it: an answer.
    pub fn print(&mut self, ui: &mut UserInterface, text: impl AsRef<str>) {
        self.push(text.as_ref(), Kind::Answer);
        self.redraw(ui);
    }

    /// Prints a line (or several) in it as an error.
    pub fn print_error(&mut self, ui: &mut UserInterface, text: impl AsRef<str>) {
        self.push(text.as_ref(), Kind::Error);
        self.redraw(ui);
    }

    /// Hands it a window event: see [`ConsoleInput`].
    pub fn handle_event(&mut self, ui: &mut UserInterface, event: &WindowEvent) -> ConsoleInput {
        if let WindowEvent::ModifiersChanged(modifiers) = event {
            self.ctrl = modifiers.state().control_key();
            return ConsoleInput::Ignored;
        }
        let WindowEvent::KeyboardInput { event: key, .. } = event else {
            return ConsoleInput::Ignored;
        };
        let PhysicalKey::Code(code) = key.physical_key else {
            return if self.open { ConsoleInput::Consumed } else { ConsoleInput::Ignored };
        };
        let pressed = key.state == ElementState::Pressed;
        if code == KeyCode::Backquote {
            if !pressed || key.repeat {
                return if self.open { ConsoleInput::Consumed } else { ConsoleInput::Ignored };
            }
            let open = !self.open;
            self.set_open(ui, open);
            return ConsoleInput::Toggled(open);
        }
        if !self.open {
            return ConsoleInput::Ignored;
        }
        if !pressed {
            return ConsoleInput::Consumed;
        }
        match code {
            KeyCode::Escape => {
                self.set_open(ui, false);
                return ConsoleInput::Toggled(false);
            }
            KeyCode::Enter | KeyCode::NumpadEnter => {
                let line = std::mem::take(&mut self.line);
                self.caret = 0;
                self.browsing = None;
                let result = self.submit(&line);
                self.blink = 0.0;
                self.redraw(ui);
                return match result {
                    Some(invocation) => ConsoleInput::Run(invocation),
                    None => ConsoleInput::Consumed,
                };
            }
            KeyCode::Backspace => {
                let from = if self.ctrl { self.word_left() } else { self.char_left() };
                self.line.replace_range(from..self.caret, "");
                self.caret = from;
            }
            KeyCode::Delete => {
                let to = if self.ctrl { self.word_right() } else { self.char_right() };
                self.line.replace_range(self.caret..to, "");
            }
            KeyCode::ArrowLeft => self.caret = if self.ctrl { self.word_left() } else { self.char_left() },
            KeyCode::ArrowRight => self.caret = if self.ctrl { self.word_right() } else { self.char_right() },
            KeyCode::Home => self.caret = 0,
            KeyCode::End => self.caret = self.line.len(),
            KeyCode::ArrowUp => self.browse(true),
            KeyCode::ArrowDown => self.browse(false),
            KeyCode::Tab => self.complete(),
            KeyCode::KeyL if self.ctrl => self.output.clear(),
            _ if self.ctrl => {}
            _ => {
                if let Some(text) = &key.text {
                    let typed: String = text.chars().filter(|c| !c.is_control() && *c != '`' && *c != '~').collect();
                    self.line.insert_str(self.caret, &typed);
                    self.caret += typed.len();
                }
            }
        }
        // The caret shown at once wherever it went.
        self.blink = 0.0;
        self.redraw(ui);
        ConsoleInput::Consumed
    }

    /// Runs `line` as if typed: the console's own commands here, the game's back as an
    /// [`Invocation`]. Prints the line, and anything wrong with it.
    pub fn submit(&mut self, line: &str) -> Option<Invocation> {
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        self.push(&format!("> {line}"), Kind::Typed);
        if self.history.last().map(String::as_str) != Some(line) {
            self.history.push(line.to_owned());
            if self.history.len() > HISTORY {
                self.history.remove(0);
            }
        }
        let mut words = line.split_whitespace();
        let word = words.next().unwrap_or_default();
        let args: Vec<String> = words.map(str::to_owned).collect();
        if word.eq_ignore_ascii_case("help") {
            self.help(args.first().map(String::as_str));
            None
        } else if word.eq_ignore_ascii_case("clear") {
            self.output.clear();
            None
        } else if let Some(command) = self.commands.iter().find(|c| c.answers_to(word)) {
            Some(Invocation { command: command.name.clone(), args, line: line.to_owned() })
        } else {
            self.push(&format!("Unknown command '{word}'. Type help for the list."), Kind::Error);
            None
        }
    }

    fn push(&mut self, text: &str, kind: Kind) {
        for line in text.lines() {
            self.output.push_back((line.to_owned(), kind));
        }
        while self.output.len() > SHOWN_LINES {
            self.output.pop_front();
        }
    }

    fn help(&mut self, about: Option<&str>) {
        let describe = |c: &ConsoleCommand| {
            let mut names = c.name.clone();
            if !c.usage.is_empty() {
                names = format!("{names} {}", c.usage);
            }
            if !c.aliases.is_empty() {
                names = format!("{names} ({})", c.aliases.join(", "));
            }
            format!("{names}  -  {}", c.help)
        };
        match about {
            Some(word) => match self.commands.iter().find(|c| c.answers_to(word)).map(describe) {
                Some(line) => self.push(&line, Kind::Answer),
                None => self.push(&format!("Unknown command '{word}'."), Kind::Error),
            },
            None => {
                let mut lines: Vec<String> = self.commands.iter().map(describe).collect();
                lines.push("help [command]  -  list the commands, or describe one".to_owned());
                lines.push("clear  -  clear the console (Ctrl+L)".to_owned());
                self.push(&lines.join("\n"), Kind::Answer);
            }
        }
    }

    fn browse(&mut self, back: bool) {
        if self.history.is_empty() {
            return;
        }
        let next = match (self.browsing, back) {
            (None, true) => Some(self.history.len() - 1),
            (None, false) => None,
            (Some(i), true) => Some(i.saturating_sub(1)),
            (Some(i), false) => (i + 1 < self.history.len()).then_some(i + 1),
        };
        self.browsing = next;
        self.line = next.map(|i| self.history[i].clone()).unwrap_or_default();
        self.caret = self.line.len();
    }

    /// Completes the command's name being typed, as far as the names starting so agree; where
    /// more than one fits, lists them.
    fn complete(&mut self) {
        let typed = self.line[..self.caret].to_ascii_lowercase();
        if typed.contains(' ') || typed.is_empty() {
            return;
        }
        let mut names: Vec<String> = self
            .commands
            .iter()
            .flat_map(|c| std::iter::once(&c.name).chain(&c.aliases))
            .map(|n| n.to_ascii_lowercase())
            .chain(["help".to_owned(), "clear".to_owned()])
            .filter(|n| n.starts_with(&typed))
            .collect();
        names.sort();
        names.dedup();
        let Some(first) = names.first() else {
            return;
        };
        let mut common = first.clone();
        for name in &names[1..] {
            let shared = common.chars().zip(name.chars()).take_while(|(a, b)| a == b).count();
            common.truncate(common.char_indices().nth(shared).map_or(common.len(), |(i, _)| i));
        }
        if names.len() == 1 {
            common.push(' ');
        } else if common == typed {
            self.push(&names.join("    "), Kind::Answer);
        }
        let rest = self.line[self.caret..].trim_start().to_owned();
        self.caret = common.len();
        self.line = common + &rest;
    }

    fn char_left(&self) -> usize {
        self.line[..self.caret].char_indices().next_back().map_or(0, |(i, _)| i)
    }

    fn char_right(&self) -> usize {
        self.line[self.caret..].chars().next().map_or(self.caret, |c| self.caret + c.len_utf8())
    }

    /// Where the word before the caret starts (past any spaces).
    fn word_left(&self) -> usize {
        let before = self.line[..self.caret].trim_end();
        before.rfind(' ').map_or(0, |i| i + 1)
    }

    /// Where the word after the caret ends (past any spaces).
    fn word_right(&self) -> usize {
        let after = &self.line[self.caret..];
        let start = after.len() - after.trim_start().len();
        after[start..].find(' ').map_or(self.line.len(), |i| self.caret + start + i)
    }

    fn caret_shown(&self) -> bool {
        self.blink < BLINK
    }

    fn fit(&mut self, ui: &mut UserInterface) {
        let width = ui.screen_size().x;
        if width != self.width && !self.panel.is_none() {
            self.width = width;
            ui.send(self.panel, WidgetMessage::Width(width));
        }
    }

    fn redraw(&self, ui: &mut UserInterface) {
        if self.prompt.is_none() {
            return;
        }
        // The newest at the bottom, by the prompt.
        let blank = SHOWN_LINES - self.output.len();
        for (index, &handle) in self.lines.iter().enumerate() {
            let (words, kind) = match index.checked_sub(blank).and_then(|i| self.output.get(i)) {
                Some((words, kind)) => (words.clone(), *kind),
                None => (String::new(), Kind::Answer),
            };
            let color = match kind {
                Kind::Typed => TYPED,
                Kind::Answer => ANSWER,
                Kind::Error => ERROR,
            };
            ui.send(handle, WidgetMessage::Foreground(Brush::Solid(color).into()));
            ui.send(handle, TextMessage::Text(words));
        }
        // The caret a bar between characters; blinking, it gives way to a space as narrow.
        let caret = if self.caret_shown() { "|" } else { " " };
        let (before, after) = self.line.split_at(self.caret);
        ui.send(self.prompt, TextMessage::Text(format!("> {before}{caret}{after}")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn console() -> Console {
        let mut console = Console::new();
        console.register(ConsoleCommand::new("togglenoclip", "Fly through everything").with_alias("tnc"));
        console
    }

    fn typed(console: &mut Console, line: &str) {
        console.line = line.to_owned();
        console.caret = line.len();
    }

    #[test]
    fn runs_a_command_by_its_alias() {
        let mut console = console();
        let run = console.submit("  TNC  fast ").expect("a command");
        assert_eq!(run.command, "togglenoclip");
        assert_eq!(run.args, vec!["fast".to_owned()]);
        assert!(console.submit("nonsense").is_none());
        assert_eq!(console.output.back().unwrap().1, Kind::Error);
        assert!(console.submit("help").is_none());
        assert!(console.output.iter().any(|(l, _)| l.starts_with("togglenoclip (tnc)")));
    }

    #[test]
    fn completes_and_remembers() {
        let mut console = console();
        typed(&mut console, "tog");
        console.complete();
        assert_eq!(console.line, "togglenoclip ");
        assert_eq!(console.caret, console.line.len());
        // Two names fit "t": listed, and completed no further than they agree.
        console.register(ConsoleCommand::new("teleport", "Go somewhere"));
        typed(&mut console, "t");
        console.complete();
        assert_eq!(console.line, "t");
        assert!(console.output.back().unwrap().0.contains("teleport"));
        console.submit("tnc");
        console.submit("help");
        typed(&mut console, "");
        console.browse(true);
        assert_eq!(console.line, "help");
        console.browse(true);
        assert_eq!(console.line, "tnc");
        console.browse(false);
        console.browse(false);
        assert_eq!(console.line, "");
    }

    #[test]
    fn moves_the_caret_by_characters_and_words() {
        let mut console = console();
        typed(&mut console, "help  tnc");
        assert_eq!(console.word_left(), 6);
        console.caret = 6;
        assert_eq!(console.word_left(), 0);
        assert_eq!(console.word_right(), 9);
        console.caret = 0;
        assert_eq!(console.word_right(), 4);
        assert_eq!(console.char_right(), 1);
        typed(&mut console, "é");
        assert_eq!(console.char_left(), 0);
    }

    #[test]
    fn a_name_registered_again_is_taken_over() {
        let mut console = console();
        console.register(ConsoleCommand::new("teleport", "Go somewhere").with_alias("tnc"));
        assert_eq!(console.submit("tnc").unwrap().command, "teleport");
        assert_eq!(console.submit("togglenoclip").unwrap().command, "togglenoclip");
    }
}
