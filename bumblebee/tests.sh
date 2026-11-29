#!/bin/sh
# Runs the Bumblebee Qwen3-TTS tests, the serving's included, on the tiny checkpoints in checkpoints/, in place of the bumblebee-testing repositories, which do not exist yet.
# Writes outputs/tests.txt.
# Run with: BUMBLEBEE_PATH=path/to/bumblebee ./tests.sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$BUMBLEBEE_PATH"
local_tests=""
trap 'rm -f $local_tests' EXIT
for pair in qwen3_tts:Qwen3TTS qwen3_tts_tokenizer:Qwen3TTSTokenizer qwen3_tts_featurizer:Qwen3TTSFeaturizer text_to_speech_qwen3_tts:TextToSpeechQwen3TTS; do
  name=${pair%%:*}
  module=${pair##*:}
  local_test=test/bumblebee/audio/${name}_local_test.exs
  local_tests="$local_tests $local_test"
  sed -e "s/${module}Test do/${module}LocalTest do/" \
    -e "s|{:hf, \"bumblebee-testing/\([^\"]*\)\"}|{:local, \"$here/checkpoints/\1\"}|" \
    "test/bumblebee/audio/${name}_test.exs" > "$local_test"
done
MIX_ENV=test mix compile > /dev/null 2>&1
# The serving test is tagged slow, as Bumblebee's serving tests are
mix test --trace --include slow $local_tests > "$here/outputs/tests.txt" 2>&1
