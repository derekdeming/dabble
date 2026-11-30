use std::{num::NonZeroUsize, process::ExitCode};

use clap::{Parser, Subcommand, ValueEnum};
use dabble::train::AdvantageEstimator;
use dabble_lab::{
    comparison::compare_estimator,
    training::{ExperimentConfig, train_addition},
};

#[derive(Parser)]
#[command(
    name = "dabble-lab",
    about = "Rust RL reference experiments; no LLM or GPU backend"
)]
struct Arguments {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compare estimator expectation and variance against the exact reward gradient.
    Compare,
    /// Train a finite arithmetic policy with verifiable rewards.
    Train {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value = "300")]
        updates: NonZeroUsize,
        #[arg(long, default_value = "8")]
        group_size: NonZeroUsize,
        #[arg(long, default_value_t = 10.0)]
        learning_rate: f64,
        #[arg(long, value_enum, default_value_t = Estimator::Grpo)]
        estimator: Estimator,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Estimator {
    Reinforce,
    Centered,
    Rloo,
    Grpo,
}

impl From<Estimator> for AdvantageEstimator {
    fn from(value: Estimator) -> Self {
        match value {
            Estimator::Reinforce => Self::Reinforce,
            Estimator::Centered => Self::GroupCentered,
            Estimator::Rloo => Self::LeaveOneOut,
            Estimator::Grpo => Self::Grpo { epsilon: 1e-8 },
        }
    }
}

fn run(arguments: Arguments) -> Result<(), Box<dyn std::error::Error>> {
    match arguments.command {
        Command::Compare => {
            println!("Exact three-action experiment, group size 3; gradient of expected reward.");
            for estimator in [
                Estimator::Reinforce,
                Estimator::Centered,
                Estimator::Rloo,
                Estimator::Grpo,
            ] {
                let comparison = compare_estimator(estimator.into())?;
                println!(
                    "{estimator:?}: gradient={:.8?}, bias={:.8}, variance={:.8}",
                    comparison.expected_gradient, comparison.bias_norm, comparison.variance
                );
                if matches!(estimator, Estimator::Reinforce) {
                    println!("Exact reward gradient: {:.8?}", comparison.true_gradient);
                }
            }
        }
        Command::Train {
            seed,
            updates,
            group_size,
            learning_rate,
            estimator,
        } => {
            let result = train_addition(ExperimentConfig {
                seed,
                updates,
                group_size,
                learning_rate,
                estimator: estimator.into(),
            })?;
            println!("Finite arithmetic sanity experiment (tabular policy, training tasks only).");
            println!(
                "seed={seed} estimator={estimator:?} group_size={group_size} learning_rate={learning_rate}"
            );
            println!(
                "expected reward: {:.6} -> {:.6}",
                result.initial_expected_reward, result.final_expected_reward
            );
            println!(
                "policy updates: {}; sampled actions: {}",
                result.policy_updates, result.sampled_actions
            );
            println!(
                "This checks the RL loop; it does not measure LLM reasoning, generalization, or distributed performance."
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Arguments::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("experiment stopped without a replacement result: {error}");
            ExitCode::FAILURE
        }
    }
}
