import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Union, Optional


class BlackScholes:
    """Black-Scholes option pricing model implementation."""

    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate Black-Scholes call option price.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            Call option price
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call_price

    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate Black-Scholes put option price.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            Put option price
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return put_price

    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """
        Calculate option delta (price sensitivity to underlying).

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'

        Returns:
            Option delta
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

        if option_type.lower() == 'call':
            return norm.cdf(d1)
        elif option_type.lower() == 'put':
            return norm.cdf(d1) - 1
        else:
            raise ValueError("option_type must be 'call' or 'put'")

    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate option gamma (delta sensitivity to underlying).

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            Option gamma
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))

    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """
        Calculate option theta (time decay).

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'

        Returns:
            Option theta (per day)
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if option_type.lower() == 'call':
            theta = ((-S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) -
                    r * K * np.exp(-r * T) * norm.cdf(d2))
        elif option_type.lower() == 'put':
            theta = ((-S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) +
                    r * K * np.exp(-r * T) * norm.cdf(-d2))
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        return theta / 365  # Convert to per day

    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate option vega (volatility sensitivity).

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility

        Returns:
            Option vega
        """
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return S * norm.pdf(d1) * np.sqrt(T) / 100  # Per 1% volatility change


class BinomialTree:
    """Binomial tree option pricing model for American and European options."""

    @staticmethod
    def price_option(S: float, K: float, T: float, r: float, sigma: float,
                    n_steps: int, option_type: str, exercise_type: str = 'european') -> float:
        """
        Price option using binomial tree model.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            n_steps: Number of time steps
            option_type: 'call' or 'put'
            exercise_type: 'european' or 'american'

        Returns:
            Option price
        """
        dt = T / n_steps
        u = np.exp(sigma * np.sqrt(dt))
        d = 1 / u
        p = (np.exp(r * dt) - d) / (u - d)

        # Initialize stock price tree
        stock_tree = np.zeros((n_steps + 1, n_steps + 1))
        for i in range(n_steps + 1):
            for j in range(i + 1):
                stock_tree[j, i] = S * (u ** (i - j)) * (d ** j)

        # Initialize option value tree
        option_tree = np.zeros((n_steps + 1, n_steps + 1))

        # Terminal option values
        for j in range(n_steps + 1):
            if option_type.lower() == 'call':
                option_tree[j, n_steps] = max(0, stock_tree[j, n_steps] - K)
            elif option_type.lower() == 'put':
                option_tree[j, n_steps] = max(0, K - stock_tree[j, n_steps])
            else:
                raise ValueError("option_type must be 'call' or 'put'")

        # Backward induction
        for i in range(n_steps - 1, -1, -1):
            for j in range(i + 1):
                option_tree[j, i] = np.exp(-r * dt) * (
                    p * option_tree[j, i + 1] + (1 - p) * option_tree[j + 1, i + 1]
                )

                # Early exercise for American options
                if exercise_type.lower() == 'american':
                    if option_type.lower() == 'call':
                        option_tree[j, i] = max(option_tree[j, i], stock_tree[j, i] - K)
                    elif option_type.lower() == 'put':
                        option_tree[j, i] = max(option_tree[j, i], K - stock_tree[j, i])

        return option_tree[0, 0]


class MonteCarlo:
    """Monte Carlo option pricing model."""

    @staticmethod
    def price_european_option(S: float, K: float, T: float, r: float, sigma: float,
                            n_simulations: int, option_type: str, random_seed: Optional[int] = None) -> tuple:
        """
        Price European option using Monte Carlo simulation.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            n_simulations: Number of Monte Carlo simulations
            option_type: 'call' or 'put'
            random_seed: Random seed for reproducibility

        Returns:
            Tuple of (option_price, standard_error)
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        # Generate random price paths
        Z = np.random.standard_normal(n_simulations)
        ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

        # Calculate payoffs
        if option_type.lower() == 'call':
            payoffs = np.maximum(ST - K, 0)
        elif option_type.lower() == 'put':
            payoffs = np.maximum(K - ST, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        # Discount payoffs to present value
        option_price = np.exp(-r * T) * np.mean(payoffs)
        standard_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_simulations)

        return option_price, standard_error

    @staticmethod
    def price_path_dependent_option(S: float, K: float, T: float, r: float, sigma: float,
                                  n_simulations: int, n_steps: int, option_type: str,
                                  barrier: Optional[float] = None, random_seed: Optional[int] = None) -> tuple:
        """
        Price path-dependent option using Monte Carlo simulation.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            n_simulations: Number of Monte Carlo simulations
            n_steps: Number of time steps per simulation
            option_type: 'asian_call', 'asian_put', 'barrier_call', 'barrier_put'
            barrier: Barrier level for barrier options
            random_seed: Random seed for reproducibility

        Returns:
            Tuple of (option_price, standard_error)
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        dt = T / n_steps
        payoffs = np.zeros(n_simulations)

        for i in range(n_simulations):
            # Generate price path
            prices = np.zeros(n_steps + 1)
            prices[0] = S

            for j in range(1, n_steps + 1):
                Z = np.random.standard_normal()
                prices[j] = prices[j-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)

            # Calculate payoff based on option type
            if option_type.lower() == 'asian_call':
                avg_price = np.mean(prices)
                payoffs[i] = max(avg_price - K, 0)
            elif option_type.lower() == 'asian_put':
                avg_price = np.mean(prices)
                payoffs[i] = max(K - avg_price, 0)
            elif option_type.lower() == 'barrier_call' and barrier is not None:
                if np.max(prices) < barrier:  # Up-and-out barrier
                    payoffs[i] = max(prices[-1] - K, 0)
                else:
                    payoffs[i] = 0
            elif option_type.lower() == 'barrier_put' and barrier is not None:
                if np.min(prices) > barrier:  # Down-and-out barrier
                    payoffs[i] = max(K - prices[-1], 0)
                else:
                    payoffs[i] = 0
            else:
                raise ValueError("Invalid option_type or missing barrier for barrier options")

        # Discount payoffs to present value
        option_price = np.exp(-r * T) * np.mean(payoffs)
        standard_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_simulations)

        return option_price, standard_error