#!/usr/bin/env zsh

# Restore the user's startup directory before zsh reads any later startup files.
if (( ${+HANABI_LIVE_ORIGINAL_ZDOTDIR} )); then
    export ZDOTDIR="$HANABI_LIVE_ORIGINAL_ZDOTDIR"
else
    unset ZDOTDIR
fi
unset HANABI_LIVE_ORIGINAL_ZDOTDIR

# Keep the command shell-local so startup subprocesses cannot inherit it.
typeset -g _hanabi_initial_command="$HANABI_LIVE_INITIAL_COMMAND"
unset HANABI_LIVE_INITIAL_COMMAND

if [[ -r "${ZDOTDIR-$HOME}/.zshenv" ]]; then
    source "${ZDOTDIR-$HOME}/.zshenv"
fi

# Width-dependent partial-line padding leaves a stray marker in narrower replays.
unsetopt prompt_sp

_hanabi_initial_line() {
    # Display and accept the command once at the first main editing prompt.
    [[ $CONTEXT == start ]] || return 0
    add-zle-hook-widget -d line-init _hanabi_initial_line
    BUFFER=$_hanabi_initial_command
    unset _hanabi_initial_command
    CURSOR=$#BUFFER
    zle .redisplay
    zle .accept-line
}

_hanabi_first_prompt() {
    # Preserve widgets installed by the user's completed shell startup.
    add-zsh-hook -d precmd _hanabi_first_prompt
    autoload -Uz add-zle-hook-widget
    add-zle-hook-widget line-init _hanabi_initial_line
}

autoload -Uz add-zsh-hook
add-zsh-hook precmd _hanabi_first_prompt
