import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal
import functools
import distrax
from typing import Sequence, Dict

from rl.models.jax_flax_compat import apply_flax_compat_patches

apply_flax_compat_patches()

# ABC_ means either pytree with all leaves having shape ABC, or a jnp.ndarray whose shape begins with ABC
# T = NUM_STEPS
# K = k
# E = NUM_ENVS
# P = NUM_PLAYERS
# B = BATCH_SIZE = NUM_ACTORS = E * P
# O = OBSERVATION_SPACE_SIZE
# A = ACTION_SPACE_SIZE
# H = HAND_SIZE
# C = NUM_COLORS
# R = NUM_RANKS
# X = C * R
# Y = H * C * R
# Z = (P - 1) * H * C * R
# D = DECK_SIZE
# M = MINIBATCH_SIZE
# W = LAYER_WIDTH
# L = NUM_RNN_LAYERS


class LSTMEncoder(nn.Module):
    hidden_size: int = 512  # TODO replace with config everywhere
    num_ff_layers: int = 2
    num_rnn_layers: int = 2

    @nn.compact
    def __call__(self, hidden_LBW_, x):
        """Encode one recurrent observation step.

        Args:
            hidden_LBW_: Layer-major encoder recurrent carry.
            x: Input observations and reset flags, or features for one dense block.

        Returns:
            Updated cell and hidden states together with encoded observation features.
        """

        # Reset completed lanes before applying the existing dense and recurrent layers.
        obs_BO, done_B = x
        y_BW = nn.relu(
            nn.Dense(
                self.hidden_size,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(obs_BO)
        )
        for layer in range(1, self.num_ff_layers):
            y_BW = nn.relu(
                nn.Dense(
                    self.hidden_size,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(y_BW)
            )

        hidden_LBW_ = tuple(
            jnp.where(
                done_B[:, None],
                self.initialize_hidden_state(
                    self.num_rnn_layers, y_BW.shape[0], self.hidden_size
                )[i],
                hidden_LBW_[i],
            )
            for i in range(len(hidden_LBW_))
        )
        cs_LBW, hs_LBW = hidden_LBW_
        new_cs_LBW, new_hs_LBW = jnp.zeros_like(cs_LBW), jnp.zeros_like(hs_LBW)

        for layer in range(self.num_rnn_layers):
            (new_c_BW, new_h_BW), y_BW = nn.LSTMCell(features=self.hidden_size)(
                (cs_LBW[layer], hs_LBW[layer]), y_BW
            )
            new_cs_LBW = new_cs_LBW.at[layer].set(new_c_BW)
            new_hs_LBW = new_hs_LBW.at[layer].set(new_h_BW)

        return (new_cs_LBW, new_hs_LBW), y_BW

    @staticmethod
    def initialize_hidden_state(num_rnn_layers, batch_size, hidden_size):
        """Initialize the established recurrent carry shape.

        Args:
            num_rnn_layers: Number of recurrent layers.
            batch_size: Number of independent sequence lanes.
            hidden_size: Feature width of each recurrent carry.

        Returns:
            Zero cell and hidden states in layer-major layout.
        """

        # Use zero carries and retain the existing recurrence-specific tuple structure.
        single_LBW = jnp.zeros((num_rnn_layers, batch_size, hidden_size))
        return (single_LBW, single_LBW)


class LSTMDecoder(nn.Module):
    card_embed_size: int
    hidden_size: int
    num_colors: int
    num_ranks: int
    hand_size: int
    num_ff_layers: int
    count_based: bool = False

    @nn.compact
    def sample_card(
        self, rng, hidden_BW_, previous_card_BX, encoded_state_BW, legal_cards_BX
    ):
        """Sample one card from count and legality logits.

        Args:
            rng: Runtime random key at the current sampling boundary.
            hidden_BW_: Decoder recurrent carry for the current card position.
            previous_card_BX: Previous card identities on the flattened identity axis.
            encoded_state_BW: Encoded observations on the flattened actor axis.
            legal_cards_BX: Per-lane legal identities for the next card.

        Returns:
            Updated hidden state, sampled card, count logits, and legality logits.
        """

        # Build both distributions before drawing a card with the original split key.
        probabilities_new_card_count_BX = legal_cards_BX / (
            legal_cards_BX.sum(axis=-1)[..., None] + 1e-10
        )
        logits_new_card_count_BX = jnp.log(probabilities_new_card_count_BX + 1e-10)
        if self.count_based:
            logits_new_card_BX = logits_new_card_count_BX
            new_hidden_BW_ = hidden_BW_
        else:
            encoded_previous_card_B_ = nn.Dense(self.card_embed_size, use_bias=False)(
                previous_card_BX
            )
            input_to_net_B_ = jnp.concatenate(
                (encoded_previous_card_B_, encoded_state_BW), axis=-1
            )
            new_hidden_BW_, y_BW = nn.LSTMCell(self.hidden_size)(
                hidden_BW_, input_to_net_B_
            )
            for layer in range(self.num_ff_layers):
                y_BW = nn.relu(
                    nn.Dense(
                        self.hidden_size,
                        kernel_init=orthogonal(2),
                        bias_init=constant(0.0),
                    )(y_BW)
                )
            logits_new_card_BX = nn.Dense(self.num_colors * self.num_ranks)(y_BW)

        logits_new_card_legal_BX = logits_new_card_BX - 1e10 * (legal_cards_BX == 0)

        rng, _rng = jax.random.split(rng)
        sampled_card_B = jax.random.categorical(_rng, logits_new_card_legal_BX, axis=-1)
        sampled_card_BX = jax.nn.one_hot(
            sampled_card_B, self.num_colors * self.num_ranks
        )
        sampled_card_BCR = sampled_card_BX.reshape(
            (sampled_card_BX.shape[0], self.num_colors, self.num_ranks)
        )
        return (
            new_hidden_BW_,
            sampled_card_BCR,
            logits_new_card_count_BX,
            logits_new_card_legal_BX,
        )

    # This scan is over the card dimension in each hand
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=1,
        out_axes=1,
        split_rngs={"params": False},
    )
    def __call__(self, carry, step):
        """Decode one teacher-forced card position.

        Args:
            carry: Existing recurrent scan carry, including its RNG and card counts.
            step: Current scanned observations or card-position inputs.

        Returns:
            Updated random key, hidden state, and remaining counts, together with card
            logits.
        """

        # Use the previous real card, then update remaining counts in their existing order.
        rng, hidden_BW_, remaining_cards_BX = (
            carry  # TODO better name for remaining cards
        )
        previous_card_BX, encoded_state_BW, card_knowledge_BX = step

        new_remaining_cards_BX = remaining_cards_BX - previous_card_BX
        legal_cards_BX = new_remaining_cards_BX * card_knowledge_BX

        rng, _rng = jax.random.split(rng)
        (
            new_hidden_BW_,
            sampled_card_BCR,
            logits_new_card_count_BX,
            logits_new_card_legal_BX,
        ) = self.sample_card(
            _rng,
            hidden_BW_,
            previous_card_BX,
            encoded_state_BW,
            legal_cards_BX,
        )

        return (
            rng,
            new_hidden_BW_,
            new_remaining_cards_BX,
        ), (
            logits_new_card_count_BX,
            logits_new_card_legal_BX,
        )

    # This scan is over the card dimension in each hand
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=1,
        out_axes=1,
        split_rngs={"params": False},
    )
    # Here we sample autoregressively, WITHOUT using teacher forcing
    def ar_sample(self, carry, step):
        """Decode and sample one autoregressive card position.

        Args:
            carry: Existing recurrent scan carry, including its RNG and card counts.
            step: Current scanned observations or card-position inputs.

        Returns:
            Updated sampling carry together with the sampled card and its logits.
        """

        # Feed each sampled card into the next position and retain the validity flag.
        rng, hidden_EW_, previous_card_EX, remaining_cards_EX, valid_E = carry
        encoded_state_EW, card_knowledge_EX = step

        legal_cards_EX = remaining_cards_EX * card_knowledge_EX

        new_valid_E = valid_E * (legal_cards_EX.sum(axis=-1) > 0)

        rng, _rng = jax.random.split(rng)
        (
            new_hidden_EW_,
            sampled_card_ECR,
            logits_new_card_count_EX,
            logits_new_card_legal_EX,
        ) = self.sample_card(
            _rng,
            hidden_EW_,
            previous_card_EX,
            encoded_state_EW,
            legal_cards_EX,
        )

        sampled_card_EX = sampled_card_ECR.reshape(
            (
                sampled_card_ECR.shape[0],
                -1,
            )
        )
        new_remaining_cards_EX = remaining_cards_EX - sampled_card_EX

        return (
            rng,
            new_hidden_EW_,
            sampled_card_EX,
            new_remaining_cards_EX,
            new_valid_E,
        ), (
            sampled_card_ECR,
            logits_new_card_count_EX,
            logits_new_card_legal_EX,
        )

    @staticmethod
    def initialize_hidden_state(batch_size, hidden_size):
        """Initialize the established recurrent carry shape.

        Args:
            batch_size: Number of independent sequence lanes.
            hidden_size: Feature width of each recurrent carry.

        Returns:
            Initial zero cell and hidden states.
        """

        # Use zero carries and retain the existing recurrence-specific tuple structure.
        single = jnp.zeros((batch_size, hidden_size))
        return (single, single)


def _sample_belief_deck(model, rng, cards_in_sampled_deck_X):
    """Construct one sampled deck from its remaining card counts.

    Args:
        model: Existing belief model supplying the fixed deck topology.
        rng: Runtime random key at the current sampling boundary.
        cards_in_sampled_deck_X: Remaining counts on the flattened identity axis.

    Returns:
        Sampled deck with the established deck, colour, and rank axes.
    """

    # Expand counts, shuffle once, and stably place empty cards using the original order.
    cards_in_new_deck_indices_D = jnp.repeat(
        jnp.arange(model.num_colors * model.num_ranks + 1),
        jnp.concatenate([cards_in_sampled_deck_X.astype(jnp.int32), jnp.array([0])]),
        total_repeat_length=model.deck_size,
    )

    def _index_to_card(idx):
        """Decode one flattened card index into a one-hot identity.

        Args:
            idx: Flattened identity index or the existing empty-card sentinel.

        Returns:
            One-hot card identity, or an empty card for the out-of-range sentinel.
        """

        # Keep the sentinel index empty while converting valid indices to color and rank.
        card_CR = jnp.zeros((model.num_colors, model.num_ranks))
        return jax.lax.cond(
            idx < model.num_colors * model.num_ranks,
            lambda: card_CR.at[
                jnp.unravel_index(idx, (model.num_colors, model.num_ranks))
            ].set(1),
            lambda: card_CR,
        )

    cards_in_new_deck_DCR = jax.vmap(_index_to_card)(cards_in_new_deck_indices_D)
    cards_in_new_deck_DCR = jax.random.permutation(rng, cards_in_new_deck_DCR)

    nonzero_cards_indices_D = 1 * (0 != cards_in_new_deck_DCR.sum(axis=[1, 2]))
    sort_indices_D = jnp.argsort(nonzero_cards_indices_D, stable=True)
    new_deck_DCR = cards_in_new_deck_DCR[sort_indices_D]

    return new_deck_DCR


class BeliefModel(nn.Module):
    hidden_size: int = 512
    num_colors: int = 5
    num_ranks: int = 5
    hand_size: int = 5
    deck_size: int = 50
    num_rnn_layers: int = 2
    num_ff_layers_encoder: int = 2
    num_ff_layers_decoder: int = 0
    count_based: bool = False

    def setup(self):
        """Construct the established encoder and decoder modules."""

        # Keep their attribute names and creation order so checkpoints retain their scopes.
        self.encoder = LSTMEncoder(
            self.hidden_size,  # replace by layer_width across the whole file
            self.num_ff_layers_encoder,
            self.num_rnn_layers,
        )
        self.decoder = LSTMDecoder(
            self.hidden_size // 8,
            self.hidden_size,
            self.num_colors,
            self.num_ranks,
            self.hand_size,
            self.num_ff_layers_decoder,
            self.count_based,
        )

    def encode(self, hidden_LBW_, obs_BO, done_B):
        """Encode observations with the configured belief model.

        Args:
            hidden_LBW_: Layer-major encoder recurrent carry.
            obs_BO: Observations on the flattened actor axis.
            done_B: Per-actor reset flags.

        Returns:
            Updated recurrent carry and encoded belief features.
        """

        # Keep count-based encoding constant and otherwise advance the existing encoder.
        if self.count_based:
            encoded_state_BW = jnp.zeros((obs_BO.shape[0], self.hidden_size))
        else:
            hidden_LBW_, encoded_state_BW = self.encoder(hidden_LBW_, (obs_BO, done_B))
        return hidden_LBW_, encoded_state_BW

    def decode(
        self, encoded_state_EW, obs_EO, rng, remaining_cards_EX, card_knowledge_EHX
    ):
        """Sample hands and decks from encoded belief state.

        Args:
            encoded_state_EW: Encoded observations for each environment.
            obs_EO: Selected-player observations for each environment.
            rng: Runtime random key at the current sampling boundary.
            remaining_cards_EX: Per-environment counts of available card identities.
            card_knowledge_EHX: Selected-player legal identities for each hand position.

        Returns:
            Validity flags, sampled hands and decks, and count and legality logits.
        """

        # Decode hand positions first, then split the returned key for deck sampling.
        initial_decoder_hidden_EW_ = self.decoder.initialize_hidden_state(
            obs_EO.shape[0], self.hidden_size
        )
        initial_card_EX = jnp.zeros((obs_EO.shape[0], self.num_colors * self.num_ranks))
        initial_valid_E = jnp.ones(obs_EO.shape[0])
        encoded_state_EHW = jnp.repeat(
            encoded_state_EW[:, None], self.hand_size, axis=1
        )

        (
            rng,
            _,
            _,
            cards_in_sampled_deck_EX,
            valid_E,
        ), (
            sampled_hand_EHCR,
            logits_new_card_count_EHX,
            logits_new_card_legal_EHX,
        ) = self.decoder.ar_sample(
            (
                rng,
                initial_decoder_hidden_EW_,
                initial_card_EX,
                remaining_cards_EX,
                initial_valid_E,
            ),
            (
                encoded_state_EHW,
                card_knowledge_EHX,
            ),
        )

        rng_E_ = jax.random.split(rng, obs_EO.shape[0])
        sampled_deck_EDCR = jax.vmap(functools.partial(_sample_belief_deck, self))(
            rng_E_, cards_in_sampled_deck_EX
        )

        return (
            valid_E,
            sampled_hand_EHCR,
            sampled_deck_EDCR,
            logits_new_card_count_EHX,
            logits_new_card_legal_EHX,
        )

    # This scan is over the time dimension
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    def __call__(
        self, carry, step
    ):  # Technically all the B shapes have to replaced by M shapes, as this is called on minibatches
        """Produce teacher-forced hand logits for one time step.

        Args:
            carry: Existing recurrent scan carry, including its RNG and card counts.
            step: Current scanned observations or card-position inputs.

        Returns:
            Updated random key and hidden state together with teacher-forced card logits.
        """

        # Encode the current observations and shift the real hand into decoder inputs.
        rng, hidden_LBW_ = carry
        obs_BO, done_B, hand_BY, remaining_cards_BX, card_knowledge_BHX = step

        new_hidden_LBW_, encoded_state_BW = self.encode(hidden_LBW_, obs_BO, done_B)
        encoded_state_BHW = jnp.repeat(
            encoded_state_BW[:, None], self.hand_size, axis=1
        )

        initial_decoder_hidden_BW_ = self.decoder.initialize_hidden_state(
            obs_BO.shape[0], self.hidden_size
        )

        initial_card_BX = jnp.zeros((obs_BO.shape[0], self.num_colors * self.num_ranks))
        hand_BHX = hand_BY.reshape((hand_BY.shape[0], self.hand_size, -1))
        previous_cards_BHX = jnp.concatenate(
            [initial_card_BX[:, None], hand_BHX[:, :-1]], axis=1
        )

        # Autoregressively decode the hand, using teacher forcing.
        (rng, _, _), (logits_new_card_count_BHX, logits_new_card_legal_BHX) = (
            self.decoder(
                (rng, initial_decoder_hidden_BW_, remaining_cards_BX),
                (
                    previous_cards_BHX,
                    encoded_state_BHW,
                    card_knowledge_BHX,
                ),
            )
        )
        return (rng, new_hidden_LBW_), (
            logits_new_card_count_BHX,
            logits_new_card_legal_BHX,
        )


def _apply_belief_sample(
    env_state_E_, hands_EPHCR, hand_EHCR, deck_EDCR, belief_player_idx, E, sampled
):
    """Apply valid sampled cards and report belief diagnostics.

    Args:
        env_state_E_: Original batched authority state.
        hands_EPHCR: Original hands grouped by environment, player, and card.
        hand_EHCR: Original selected-player hands.
        deck_EDCR: Original batched draw piles.
        belief_player_idx: Selected belief-player index for each environment.
        E: Number of environments in the original authority batch.
        sampled: Original decoder outputs: validity, sampled cards, and logits.

    Returns:
        Environment state with sampled hands and deck, together with belief diagnostics.
    """

    # Measure both entropies before blending invalid samples back to their real cards.
    (
        valid_E,
        sampled_hand_EHCR,
        sampled_deck_EDCR,
        logits_new_card_count_EHX,
        logits_new_card_legal_EHX,
    ) = sampled
    entropy_count = distrax.Categorical(logits_new_card_count_EHX).entropy().mean()
    entropy_legal = distrax.Categorical(logits_new_card_legal_EHX).entropy().mean()

    valid_E111 = valid_E.reshape(-1, 1, 1, 1)
    hand_to_use_EHCR = hand_EHCR * (1 - valid_E111) + sampled_hand_EHCR * valid_E111
    hands_to_use_EPHCR = hands_EPHCR.at[jnp.arange(E), belief_player_idx].set(
        hand_to_use_EHCR
    )
    deck_to_use_EDCR = deck_EDCR * (1 - valid_E111) + sampled_deck_EDCR * valid_E111

    #
    # sampled_remaining_cards_EX = sampled_hand_EHCR.sum(axis=1).reshape((E, -1)) + sampled_deck_EDCR.sum(axis=1).reshape((E, -1))
    # jax.debug.print("same remaining_cards {}", 0 == jnp.sum(jnp.abs(sampled_remaining_cards_EX != remaining_cards_EX)))
    # jax.debug.print("same num_cards_in_hand {}", 0 == jnp.sum(jnp.abs(hand_EHCR.sum(axis=[1,2,3]) != sampled_hand_EHCR.sum(axis=[1,2,3]))))
    # jax.debug.print("same num_cards_in_deck {}", 0 == jnp.sum(jnp.abs(deck_EDCR.sum(axis=[1,2,3]) != sampled_deck_EDCR.sum(axis=[1,2,3]))))
    # nonzero_cards_ED = 0 != deck_EDCR.sum(axis=[2,3])
    # sampled_nonzero_cards_ED = 0 != sampled_deck_EDCR.sum(axis=[2,3])
    # jax.debug.print("deck has nonzero cards in same positions {}", 0 == jnp.sum(jnp.abs(nonzero_cards_ED != sampled_nonzero_cards_ED)))
    # jax.debug.print("valid_E {}", valid_E.mean())
    # hands_to_use_EPHX = hands_to_use_EPHCR.reshape(card_knowledge_EPHX.shape)
    # jax.debug.print("no illegal_cards {}", 0 == jnp.sum(hands_to_use_EPHX * (1 - card_knowledge_EPHX)))

    return (
        env_state_E_.replace(player_hands=hands_to_use_EPHCR, deck=deck_to_use_EDCR),
        {
            "valid_percentage_hands": valid_E.mean(),
            "entropy_legal": entropy_legal,
            "entropy_count": entropy_count,
        },
    )


def sample_hand_from_belief_learned(
    bm_train_state,
    rng,
    env_state_E_,
    encoded_state_BW,
    obs_BO,
    belief_player_idx,
    card_knowledge_EPHX=None,
):  # TODO could put all this into BeliefModel.decode??? Or fit decode in here?
    """Sample one belief player hand and return a substituted environment.

    Args:
        bm_train_state: Belief-model parameters and apply function.
        rng: Runtime random key at the current sampling boundary.
        env_state_E_: Original batched authority state.
        encoded_state_BW: Encoded observations on the flattened actor axis.
        obs_BO: Observations on the flattened actor axis.
        belief_player_idx: Selected belief-player index for each environment.
        card_knowledge_EPHX: Optional per-player knowledge override for sampling.

    Returns:
        Environment state with the sampled hand and deck, together with belief
        diagnostics.
    """

    # Select the same player observations and remaining cards before invoking the decoder.
    hands_EPHCR = env_state_E_.player_hands
    E, P = hands_EPHCR.shape[:2]
    encoded_state_EW = encoded_state_BW.reshape((P, E, -1)).swapaxes(0, 1)[
        jnp.arange(E), belief_player_idx
    ]
    obs_EO = obs_BO.reshape((P, E, -1)).swapaxes(0, 1)[jnp.arange(E), belief_player_idx]
    hand_EHCR = hands_EPHCR[jnp.arange(E), belief_player_idx]
    deck_EDCR = env_state_E_.deck
    remaining_cards_EX = deck_EDCR.sum(axis=1).reshape((E, -1)) + hand_EHCR.sum(
        axis=1
    ).reshape((E, -1))
    if card_knowledge_EPHX is None:
        card_knowledge_EPHX = env_state_E_.card_knowledge
    card_knowledge_EHX = card_knowledge_EPHX[jnp.arange(E), belief_player_idx]

    sampled = bm_train_state.apply_fn(
        bm_train_state.params,
        encoded_state_EW,
        obs_EO,
        rng,
        remaining_cards_EX,
        card_knowledge_EHX,
        method=BeliefModel.decode,
    )
    return _apply_belief_sample(
        env_state_E_, hands_EPHCR, hand_EHCR, deck_EDCR, belief_player_idx, E, sampled
    )


class ScannedMultiLayerGRU(nn.Module):
    num_layers: int

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry_LBW, x_B_):
        """Advance the stacked GRU carry for one sequence step.

        Args:
            carry_LBW: Layer-major GRU recurrent carry.
            x_B_: Current sequence features and reset flags.

        Returns:
            Updated GRU carry and encoded features.
        """

        # Reset finished lanes and pass each layer output into the next existing cell.
        ins_BW, resets_B = x_B_
        carry_LBW = jnp.where(
            resets_B[None, :, None],
            self.initialize_hidden_state(
                self.num_layers, ins_BW.shape[0], ins_BW.shape[1]
            ),
            carry_LBW,
        )
        new_carry_LBW = jnp.zeros_like(carry_LBW)
        y_BW = ins_BW

        for layer in range(self.num_layers):
            new_carry_at_layer_BW, y_BW = nn.GRUCell(features=ins_BW.shape[1])(
                carry_LBW[layer], y_BW
            )
            new_carry_LBW = new_carry_LBW.at[layer].set(new_carry_at_layer_BW)

        return new_carry_LBW, y_BW

    @staticmethod
    def initialize_hidden_state(num_rnn_layers, batch_size, hidden_size):
        """Initialize the established recurrent carry shape.

        Args:
            num_rnn_layers: Number of recurrent layers.
            batch_size: Number of independent sequence lanes.
            hidden_size: Feature width of each recurrent carry.

        Returns:
            Zero GRU carry with the configured layer, batch, and hidden axes.
        """

        # Use zero carries and retain the existing recurrence-specific tuple structure.
        return jnp.zeros((num_rnn_layers, batch_size, hidden_size))


class ScannedMultiLayerLSTM(nn.Module):
    num_layers: int

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry_LBW_, x_B_):
        """Advance the stacked LSTM carry for one sequence step.

        Args:
            carry_LBW_: Layer-major LSTM cell and hidden carries.
            x_B_: Current sequence features and reset flags.

        Returns:
            Updated LSTM cell and hidden states together with encoded features.
        """

        # Reset finished lanes and retain separate cell and hidden arrays for every layer.
        ins_BW, resets_B = x_B_

        carry_LBW_ = tuple(
            jnp.where(
                resets_B[None, :, None],
                self.initialize_hidden_state(
                    self.num_layers, ins_BW.shape[0], ins_BW.shape[1]
                )[i],
                carry_LBW_[i],
            )
            for i in range(len(carry_LBW_))
        )
        cs_LBW, hs_LBW = carry_LBW_
        new_cs_LBW, new_hs_LBW = jnp.zeros_like(cs_LBW), jnp.zeros_like(hs_LBW)
        y_BW = ins_BW
        for layer in range(self.num_layers):
            (new_c_BW, new_h_BW), y_BW = nn.LSTMCell(features=ins_BW.shape[1])(
                (cs_LBW[layer], hs_LBW[layer]), y_BW
            )
            new_cs_LBW = new_cs_LBW.at[layer].set(new_c_BW)
            new_hs_LBW = new_hs_LBW.at[layer].set(new_h_BW)

        return (new_cs_LBW, new_hs_LBW), y_BW

    @staticmethod
    def initialize_hidden_state(num_rnn_layers, batch_size, hidden_size):
        """Initialize the established recurrent carry shape.

        Args:
            num_rnn_layers: Number of recurrent layers.
            batch_size: Number of independent sequence lanes.
            hidden_size: Feature width of each recurrent carry.

        Returns:
            Initial zero LSTM cell and hidden states.
        """

        # Use zero carries and retain the existing recurrence-specific tuple structure.
        single = jnp.zeros((num_rnn_layers, batch_size, hidden_size))
        return (single, single)


def _make_policy_dense_block(config, dropout_rate, training):
    """Bind the existing dense-layer normalization and dropout options.

    Args:
        config: Resolved actor-critic configuration.
        dropout_rate: Configured dropout probability.
        training: Whether to enable the existing training-time dropout behavior.

    Returns:
        Dense-block callable and the configured dropout and normalization flags.
    """

    # Capture the configuration once while leaving module creation in the caller scope.
    use_layer_norm = config.get("LAYER_NORM", False)
    use_dropout = dropout_rate > 0.0
    act_fn_name = config.get("ACT_FN", "relu")
    act_fn = nn.gelu if act_fn_name == "gelu" else nn.relu

    pre_dropout = config.get("PRE_LSTM_DROPOUT", True)
    post_layer_norm = config.get("POST_LSTM_LAYER_NORM", True)

    def dense_block(x, width, apply_dropout=True, apply_layer_norm=True):
        """Apply one existing dense, normalization, activation, and dropout block.

        Args:
            x: Input observations and reset flags, or features for one dense block.
            width: Output feature width.
            apply_dropout: Whether this block uses the configured dropout.
            apply_layer_norm: Whether this block uses the configured layer normalization.

        Returns:
            Features after the configured dense, normalization, activation, and dropout
            operations.
        """

        # Create layers in their original order so automatic Flax names remain stable.
        x = nn.Dense(
            width, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        if use_layer_norm and apply_layer_norm:
            x = nn.LayerNorm()(x)
        x = act_fn(x)
        if use_dropout and apply_dropout:
            x = nn.Dropout(rate=dropout_rate)(x, deterministic=not training)
        return x

    return dense_block, pre_dropout, post_layer_norm


def _recurrent_embedding(
    config, hidden, recurrent_obs, dones, dense_block, pre_dropout
):
    """Encode the shared recurrent policy features.

    Args:
        config: Resolved actor-critic configuration.
        hidden: Existing policy recurrent carry.
        recurrent_obs: Observations selected for the recurrent stream.
        dones: Reset flags aligned with the sequence and actor axes.
        dense_block: Dense-block callable sharing the original compact module scope.
        pre_dropout: Whether to apply dropout before the recurrent cell.

    Returns:
        Updated recurrent carry and its recurrent embedding.
    """

    # Embed observations before advancing the selected recurrent cell with reset flags.
    recurrent_embedding = dense_block(
        recurrent_obs, config["LAYER_WIDTH"], apply_dropout=pre_dropout
    )

    for _ in range(max(0, config["NUM_FF_LAYERS"] - 1)):
        recurrent_embedding = dense_block(
            recurrent_embedding, config["LAYER_WIDTH"], apply_dropout=pre_dropout
        )

    rnn_in_TB_ = (recurrent_embedding, dones)
    if config["RNN"] == "LSTM":
        hidden, recurrent_embedding = ScannedMultiLayerLSTM(config["NUM_RNN_LAYERS"])(
            hidden, rnn_in_TB_
        )
    elif config["RNN"] == "GRU":
        hidden, recurrent_embedding = ScannedMultiLayerGRU(config["NUM_RNN_LAYERS"])(
            hidden, rnn_in_TB_
        )

    return hidden, recurrent_embedding


def _policy_streams(
    config,
    hidden,
    recurrent_obs,
    dones,
    actor_embedding,
    critic_embedding,
    dense_block,
    pre_dropout,
):
    # FF case
    """Combine recurrent features with the configured private streams.

    Args:
        config: Resolved actor-critic configuration.
        hidden: Existing policy recurrent carry.
        recurrent_obs: Observations selected for the recurrent stream.
        dones: Reset flags aligned with the sequence and actor axes.
        actor_embedding: Existing actor private-stream embedding.
        critic_embedding: Existing critic private-stream embedding.
        dense_block: Dense-block callable sharing the original compact module scope.
        pre_dropout: Whether to apply dropout before the recurrent cell.

    Returns:
        Updated recurrent carry, actor features, and critic features.
    """

    # Preserve the actor and critic combination order and the configured arithmetic.
    if config["RNN"] not in ["LSTM", "GRU"]:
        actor_features = actor_embedding
        critic_features = critic_embedding
    # RNN case
    else:
        hidden, recurrent_embedding = _recurrent_embedding(
            config, hidden, recurrent_obs, dones, dense_block, pre_dropout
        )

        actor_features = recurrent_embedding
        critic_features = recurrent_embedding
        if config["ACTOR_FF_STREAM"]:
            if config["MULTIPLY_PUBLIC_PRIVATE"]:
                actor_features = actor_embedding * actor_features
            else:
                actor_features = jnp.concatenate(
                    [actor_embedding, actor_features], axis=-1
                )  # Strictly speaking the last dimension is 2 * B
        if config["CRITIC_FF_STREAM"]:
            if config["MULTIPLY_PUBLIC_PRIVATE"]:
                critic_features = critic_embedding * critic_features
            else:
                critic_features = jnp.concatenate(
                    [critic_embedding, critic_features], axis=-1
                )  # Strictly speaking the last dimension is 2 * B

    return hidden, actor_features, critic_features


def _policy_features(
    config, hidden, actor_obs, critic_obs, recurrent_obs, dones, dropout_rate, training
):
    """Build actor and critic features in their original layer order.

    Args:
        config: Resolved actor-critic configuration.
        hidden: Existing policy recurrent carry.
        actor_obs: Observations supplied to the actor private stream.
        critic_obs: Observations supplied to the critic private stream.
        recurrent_obs: Observations selected for the recurrent stream.
        dones: Reset flags aligned with the sequence and actor axes.
        dropout_rate: Configured dropout probability.
        training: Whether to enable the existing training-time dropout behavior.

    Returns:
        Updated recurrent carry, actor features, and critic features.
    """

    # Create both private streams before recurrence, then apply the final dense blocks.
    dense_block, pre_dropout, post_layer_norm = _make_policy_dense_block(
        config, dropout_rate, training
    )
    actor_embedding = dense_block(actor_obs, config["LAYER_WIDTH"])
    critic_embedding = dense_block(critic_obs, config["LAYER_WIDTH"])
    for _ in range(config["NUM_RNN_LAYERS"]):
        actor_embedding = dense_block(actor_embedding, config["LAYER_WIDTH"])
        critic_embedding = dense_block(critic_embedding, config["LAYER_WIDTH"])

    hidden, actor_features, critic_features = _policy_streams(
        config,
        hidden,
        recurrent_obs,
        dones,
        actor_embedding,
        critic_embedding,
        dense_block,
        pre_dropout,
    )

    for _ in range(config["NUM_FF_LAYERS"]):
        actor_features = dense_block(
            actor_features, config["LAYER_WIDTH"], apply_layer_norm=post_layer_norm
        )
        critic_features = dense_block(
            critic_features, config["LAYER_WIDTH"], apply_layer_norm=post_layer_norm
        )

    return hidden, actor_features, critic_features


class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    def setup(self):
        """Resolve private observation width for the configured topology."""

        # Keep the existing topology defaults before calculating the private hand width.
        assert self.config["RNN"] in [False, "LSTM", "GRU"]
        NUM_PLAYERS = (
            self.config["ENV_KWARGS"]["num_agents"]
            if "num_agents" in self.config["ENV_KWARGS"]
            else 2
        )
        NUM_COLORS = (
            self.config["ENV_KWARGS"]["num_colors"]
            if "num_colors" in self.config["ENV_KWARGS"]
            else 5
        )
        NUM_RANKS = (
            self.config["ENV_KWARGS"]["num_ranks"]
            if "num_ranks" in self.config["ENV_KWARGS"]
            else 5
        )
        HAND_SIZE = 5 if NUM_PLAYERS < 4 else 4
        self.OBS_PRIVATE_SIZE = (NUM_PLAYERS - 1) * HAND_SIZE * NUM_COLORS * NUM_RANKS

    @nn.compact
    def __call__(self, hidden_state_LBW_, x_TB_, training: bool = False):
        """Produce policy logits, value estimates, and recurrent carry.

        Args:
            hidden_state_LBW_: Policy recurrent carry from the preceding time step.
            x_TB_: Observation, hand, reset, and legal-action tensors for the sequence.
            training: Whether to enable the existing training-time dropout behavior.

        Returns:
            Updated recurrent carry, action logits, and value estimates.
        """

        # Keep every layer inside this compact scope and preserve its creation order.
        obs_TBO, hand_TBY, dones_TB, avail_actions_TBA = x_TB_
        dropout_rate = self.config.get("DROPOUT_RATE", 0.0)

        # UNIFORMLY RANDOM POLICY
        if self.config["TRAIN_BELIEF_MODEL"] and not self.config["ACTOR_CRITIC_FOLDER"]:
            action_logits_TBA = jnp.zeros_like(avail_actions_TBA) - 1e10 * (
                1 - avail_actions_TBA
            )
            critic_TB = 1.0 * jnp.zeros_like(dones_TB)
            return hidden_state_LBW_, action_logits_TBA, critic_TB

        if self.config["PUBLIC_RNN"]:
            obs_rnn_TB_ = obs_TBO[..., self.OBS_PRIVATE_SIZE :]
        else:
            obs_rnn_TB_ = obs_TBO

        obs_actor_TBO = obs_TBO

        if self.config["CRITIC_CENTRALIZED"]:
            obs_critic_TB_ = jnp.concatenate(
                [hand_TBY, obs_TBO], axis=-1
            )  # Last dimension is Y + O
        else:
            obs_critic_TB_ = obs_TBO

        hidden_state_LBW_, actor_mean_TBW, critic_mean_TBW = _policy_features(
            self.config,
            hidden_state_LBW_,
            obs_actor_TBO,
            obs_critic_TB_,
            obs_rnn_TB_,
            dones_TB,
            dropout_rate,
            training,
        )

        action_logits_TBA = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean_TBW)
        action_logits_TBA = action_logits_TBA - 1e10 * (1 - avail_actions_TBA)

        critic_TB1 = nn.Dense(1, kernel_init=orthogonal(1), bias_init=constant(0.0))(
            critic_mean_TBW
        )
        critic_TB = critic_TB1.squeeze(-1)

        return hidden_state_LBW_, action_logits_TBA, critic_TB

    @staticmethod
    def initialize_hidden_state(rnn, num_rnn_layers, batch_size, hidden_size):
        """Initialize the established recurrent carry shape.

        Args:
            rnn: Configured recurrence type, or False for feedforward inference.
            num_rnn_layers: Number of recurrent layers.
            batch_size: Number of independent sequence lanes.
            hidden_size: Feature width of each recurrent carry.

        Returns:
            Initial recurrent carry for the configured recurrent architecture.
        """

        # Use zero carries and retain the existing recurrence-specific tuple structure.
        if rnn == "LSTM":
            initial_hidden_state_LBW_ = ScannedMultiLayerLSTM.initialize_hidden_state(
                num_rnn_layers, batch_size, hidden_size
            )
        elif rnn == "GRU":
            initial_hidden_state_LBW_ = ScannedMultiLayerGRU.initialize_hidden_state(
                num_rnn_layers, batch_size, hidden_size
            )
        else:
            initial_hidden_state_LBW_ = ScannedMultiLayerGRU.initialize_hidden_state(
                1, batch_size, 1
            )
        return initial_hidden_state_LBW_
