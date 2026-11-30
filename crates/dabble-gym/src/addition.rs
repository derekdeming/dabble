//! Finite arithmetic environment for checking the RL loop, not an LLM benchmark.

use crate::{Environment, Transition};
use dabble_types::{ContractError, Reward};
use thiserror::Error;

pub const ACTIONS: usize = 10;
pub const TASKS: usize = ACTIONS * ACTIONS;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdditionTask {
    left: u8,
    right: u8,
}

impl AdditionTask {
    pub fn new(left: u8, right: u8) -> Result<Self, AdditionError> {
        if usize::from(left) >= ACTIONS || usize::from(right) >= ACTIONS {
            return Err(AdditionError::InvalidOperand);
        }
        Ok(Self { left, right })
    }

    pub fn index(self) -> usize {
        usize::from(self.left) * ACTIONS + usize::from(self.right)
    }

    pub fn answer(self) -> usize {
        (usize::from(self.left) + usize::from(self.right)) % ACTIONS
    }

    pub fn all() -> impl Iterator<Item = Self> {
        (0..10).flat_map(|left| (0..10).map(move |right| Self { left, right }))
    }
}

#[derive(Debug, Error)]
pub enum AdditionError {
    #[error("addition operands must be decimal digits")]
    InvalidOperand,
    #[error("the action must be a decimal digit")]
    InvalidAction,
    #[error("reset the environment before submitting an answer")]
    NotActive,
    #[error(transparent)]
    Contract(#[from] ContractError),
}

pub struct AdditionEnvironment {
    task: AdditionTask,
    active: bool,
}

impl AdditionEnvironment {
    pub fn new(task: AdditionTask) -> Self {
        Self {
            task,
            active: false,
        }
    }
}

impl Environment for AdditionEnvironment {
    type Observation = AdditionTask;
    type Action = usize;
    type Error = AdditionError;

    fn reset(&mut self) -> Result<AdditionTask, AdditionError> {
        self.active = true;
        Ok(self.task)
    }

    fn step(&mut self, action: &usize) -> Result<Transition<AdditionTask>, AdditionError> {
        if !self.active {
            return Err(AdditionError::NotActive);
        }
        if *action >= ACTIONS {
            return Err(AdditionError::InvalidAction);
        }
        let reward = Reward::new(f64::from(*action == self.task.answer()))?;
        self.active = false;
        Ok(Transition::Complete { reward })
    }
}
