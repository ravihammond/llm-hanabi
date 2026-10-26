# Shell completions for llm-hanabi pipeline commands.
# Usage: source completions.bash   (or run: make setup-completions)

_HANABI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")" && pwd)"
_HANABI_CONFIGS="$_HANABI_ROOT/src/rl/pipeline_configs"

# Wrapper: `pipeline <TAB>` completes config paths, then delegates to make.
pipeline() {
  # Pass the selected package configuration and remaining options to Make.
  make -C "$_HANABI_ROOT" --no-print-directory pipeline cfg="/home/$USER/src/rl/pipeline_configs/$1" "${@:2}"
}

if [[ -n "$ZSH_VERSION" ]]; then
  _pipeline_zsh() {
    # Offer existing package configurations before the established optional flags.
    local -a configs
    configs=(${(f)"$(find "$_HANABI_CONFIGS" -name "*.yaml" 2>/dev/null \
      | sed "s|$_HANABI_CONFIGS/||" | sort)"})
    _arguments "1: :($configs)" \
               "*: :(gpu= dry=1)"
  }
  compdef _pipeline_zsh pipeline

elif [[ -n "$BASH_VERSION" ]]; then
  _pipeline_bash() {
    # Filter existing package configurations by the word currently being typed.
    local cur="${COMP_WORDS[COMP_CWORD]}"
    local configs
    configs=$(find "$_HANABI_CONFIGS" -name "*.yaml" 2>/dev/null \
      | sed "s|$_HANABI_CONFIGS/||" | sort)
    mapfile -t COMPREPLY < <(compgen -W "$configs" -- "$cur")
  }
  complete -F _pipeline_bash pipeline
fi
