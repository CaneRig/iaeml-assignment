import jax
import chex
import equinox

from typing import Tuple

from env.base import BaseEnvParams, BaseEnvState, BaseEnv, BaseEnvObservation


class AutoResetWrapper(equinox.Module):
    """Restart terminal episodes while returning the terminal reward and diagnostics."""

    env: type[BaseEnv] = equinox.field(static=True)
    env_params: BaseEnvParams = equinox.field(static=True)
    init_state: BaseEnvState = equinox.field(static=True)

    @equinox.filter_jit
    def reset(
        self,
        key: chex.PRNGKey,
        *args: object,
    ) -> Tuple[BaseEnvObservation, BaseEnvState]:
        """Restore the initial snapshot captured by the wrapper."""
        jax.debug.print("Autoreset!")
        obs, state = self.env.reset(key, self.env_params, self.init_state)
        return obs, state

    @equinox.filter_jit
    def step(
        self,
        key: chex.PRNGKey,
        state: BaseEnvState,
        action: chex.Array,
        *args: object,
    ) -> Tuple[BaseEnvObservation, BaseEnvState, chex.Scalar, chex.Array, dict]:
        """Advance the environment and replace the state on a terminal tick."""
        obs, new_state, reward, done, info = self.env.step(
            key, state, action, self.env_params
        )

        def reset_state(_):
            new_obs, new_st = self.reset(key, self.env_params, self.init_state)
            # Keep the reward and diagnostics from the episode that just ended.
            return new_obs, new_st, reward, info

        # If done, reset
        obs, new_state, reward, info = jax.lax.cond(
            done,
            reset_state,
            lambda _: (obs, new_state, reward, info),
            operand=None,
        )

        return obs, new_state, reward, done, info
